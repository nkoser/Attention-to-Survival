from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import torch.nn.functional as F
import pandas as pd
import timm
import torch
from einops import rearrange, repeat
from monai.data import DataLoader
from torch import nn
from torchvision.models import resnet50, ResNet50_Weights

from config import Config
from create_pseudo_report.create_clinical_encoding import compute_clinical_stats
from dataset.hip_dataset import FusionDataset
from models.dctm import get_model
from models.dctm_refactored import get_model_2
from utils import get_train_val_ids, cast_columns


# @dataclass
# # class ClinicalSpec:
#     continuous: List[str]  # age weight height
#     categorical: Dict[str, int]  # smoke, drink, hip50
#     d_model: int = 512
#     d_name: int = 32
#     d_value: int = 480
#     use_missing_token: bool = True


# class ClinicalTokenizer(nn.Module):

#     def __init__(self, spec: ClinicalSpec, *args, **kwargs):
#         super().__init__(*args, **kwargs)
#         self.spec = spec

#         # name embeddings
#         self.name_embeds = nn.ModuleDict({
#             f: nn.Embedding(1, spec.d_name) for f in (spec.continuous + list(spec.categorical.keys()))
#         })

#         # Continuous value embeddings
#         self.cont_proj = nn.ModuleDict({
#             f: nn.Linear(1, spec.d_value) for f in spec.continuous
#         })

#         self.cat_embeds = nn.ModuleDict()
#         for f, vocab in spec.categorical.items():
#             n = vocab + (1 if spec.use_missing_token else 0)
#             self.cat_embeds[f] = nn.Embedding(n, spec.d_value)

#         # Optionaler Missing-Vektor für kontinuierliche Werte
#         if spec.use_missing_token:
#             self.missing_value = nn.Parameter(torch.zeros(spec.d_value))
#             nn.init.normal_(self.missing_value, std=0.02)

#     def forward(
#             self,
#             batch_cont: Dict[str, torch.Tensor],  # {feat: [B]} float32 (z-normed), NaN erlaubt
#             batch_cat: Dict[str, torch.Tensor],  # {feat: [B]} int64 (0..vocab-1), -1 für missing
#     ) -> Tuple[torch.Tensor, torch.Tensor]:
#         """
#         Returns:
#           tokens: [B, N_clin, d_model]
#           mask:   [B, N_clin]  (True=valid, False=padding/missing-hard)
#         """
#         B = None
#         tokens = []
#         masks = []

#         # continuous
#         for f in self.spec.continuous:
#             x = batch_cont[f].unsqueeze(-1)  # [B,1]
#             B = x.size(0) if B is None else B
#             name = self.name_embeds[f](torch.zeros(B, 1, dtype=torch.long, device=x.device)).squeeze(1)  # [B,d_name]
#             is_nan = torch.isnan(x).squeeze(-1)  # [B]
#             x = torch.nan_to_num(x, nan=0.0)
#             # assert x.dtype == torch.float32, f"expected torch.float32 but got {x.dtype}"
#             try:
#                 assert x.dtype == torch.float32, f"expected torch.float32 but got {x.dtype}"
#             except AssertionError:
#                 print("x:", x, f)
#                 raise
#             value = self.cont_proj[f](x)  # [B,d_value]
#             if self.spec.use_missing_token:
#                 value = torch.where(
#                     is_nan.unsqueeze(-1),
#                     self.missing_value.unsqueeze(0).expand_as(value),
#                     value
#                 )
#             tok = torch.cat([name, value], dim=-1)  # [B, d_model]
#             tokens.append(tok)
#             masks.append(~is_nan)  # missing -> False

#         # categorical
#         for f, emb in self.cat_embeds.items():
#             idx = batch_cat[f].clone()  # [B]
#             B = idx.size(0) if B is None else B
#             name = self.name_embeds[f](torch.zeros(B, 1, dtype=torch.long, device=idx.device)).squeeze(1)
#             if self.spec.use_missing_token:
#                 # map -1 (missing) -> 0, sonst +1 (verschiebt echte Klassen)
#                 miss = (idx < 0)
#                 idx = torch.where(miss, torch.zeros_like(idx), idx + 1)
#             value = emb(idx)  # [B, d_value]
#             tok = torch.cat([name, value], dim=-1)  # [B, d_model]
#             tokens.append(tok)
#             masks.append(
#                 ~(idx == 0) if self.spec.use_missing_token else torch.ones(B, dtype=torch.bool, device=idx.device))

#         clin_tokens = torch.stack(tokens, dim=1)  # [B, N_clin, d_model]
#         clin_mask = torch.stack(masks, dim=1)  # [B, N_clin]
#         return clin_tokens, clin_mask






class DLBaselineModel(nn.Module):
    # Based on Paper: Development of a Spine X-Ray-Based Fracture Prediction Model Using a Deep Learning Algorithm (https://pmc.ncbi.nlm.nih.gov/articles/PMC9449110/)
    def __init__(
            self,
            d_model=512,
            n_clinical_features=8,
            model=resnet50,
            weights=ResNet50_Weights.DEFAULT,
            task="cox",
            dctm_config: Dict | None = None,
            use_embeddings: bool = False,
            cont_keys: Optional[List[str]] = None,
            cat_sizes: Optional[Dict[str, int]] = None,
            cat_emb_dim: int = 4,
            use_cont_projection: bool = False,
            cont_proj_dim: int = 4,
    ):
        super().__init__()
        self.dctm_config = dctm_config
        self.task = task
        self.use_embeddings = use_embeddings
        self.cont_keys = cont_keys or []
        self.cat_sizes = cat_sizes or {}
        self.cat_keys = list(self.cat_sizes.keys())
        self.cat_emb_dim = cat_emb_dim
        self.use_cont_projection = use_cont_projection
        self.cont_proj_dim = cont_proj_dim

        self.vision = model(weights=weights)
        self.vision.fc = nn.Identity()
        for param in self.vision.parameters():
            param.requires_grad = False
        self.vision.eval()
        if task == "cox":
            self.head = nn.Linear(d_model, 1)  # log-risk
        elif task == "binary":
            self.head = nn.Linear(d_model, 1)  # logit
        elif task == 'dctm':
            self.head = get_model(**self.dctm_config)
        else:
            raise ValueError("task must be 'cox' or 'binary'")

        if self.use_embeddings:
            self.cat_embeddings = nn.ModuleDict({
                k: nn.Embedding(v + 1, cat_emb_dim) for k, v in self.cat_sizes.items()
            })
        else:
            self.cat_embeddings = None

        if self.use_cont_projection:
            self.cont_projections = nn.ModuleDict({
                k: nn.Linear(1, cont_proj_dim) for k in self.cont_keys
            })
        else:
            self.cont_projections = None

        if self.use_embeddings or self.use_cont_projection:
            cont_dim = len(self.cont_keys) * (cont_proj_dim if self.use_cont_projection else 1)
            cat_dim = len(self.cat_sizes) * (cat_emb_dim if self.use_embeddings else 1)
            n_clinical_features = cont_dim + cat_dim

        self.mlp = nn.Sequential(
            nn.Linear(2048 + n_clinical_features, 1024),
            nn.ReLU(), # Not in Paper but added here
            nn.Linear(1024, d_model)
        )

    def _build_clinical(self, batch_cont: Dict[str, torch.Tensor], batch_cat: Dict[str, torch.Tensor]) -> torch.Tensor:
        cont = None
        if self.cont_keys:
            cont_vals = []
            for k in self.cont_keys:
                x = batch_cont[k].float().unsqueeze(-1)
                x = torch.nan_to_num(x, nan=0.0)
                if self.use_cont_projection:
                    cont_vals.append(self.cont_projections[k](x))
                else:
                    cont_vals.append(x)
            cont = torch.cat(cont_vals, dim=-1)

        cat = None
        if self.cat_keys:
            cat_embs = []
            if self.use_embeddings:
                for k in self.cat_keys:
                    idx = batch_cat[k].long()
                    idx = torch.where(idx < 0, torch.zeros_like(idx), idx + 1)
                    cat_embs.append(self.cat_embeddings[k](idx))
                cat = torch.cat(cat_embs, dim=-1)
            else:
                cat = torch.stack([batch_cat[k].float() for k in self.cat_keys], dim=1)

        if cont is None:
            return cat
        if cat is None:
            return cont
        return torch.cat([cont, cat], dim=-1)

    def forward(
            self,
            images: torch.Tensor,
            combined: Optional[torch.Tensor] = None,
            batch_cont: Optional[Dict[str, torch.Tensor]] = None,
            batch_cat: Optional[Dict[str, torch.Tensor]] = None,
            time=None,
    ):
        self.vision.eval()
        with torch.no_grad():
            vis = self.vision(images)  # [B, feat_dim] (e.g. 2048 for resnet50)

       # Concat vision features with clinical features
        if self.use_embeddings or self.use_cont_projection:
            clin = self._build_clinical(batch_cont, batch_cat)
        else:
            clin = combined
        z = torch.cat([vis, clin], dim=-1)  # [B, feat_dim + C_clin]

        # Feed features through MLP
        z = self.mlp(z)  # [B, d_model]

        # dctm head expects (z, time)
        if self.dctm_config:
            out = self.head(z, time).squeeze(-1)
            return out

        out = self.head(z).squeeze(-1)
        return out

    def forward_loss(self, images,
                     combined: Optional[torch.Tensor] = None,
                     batch_cont: Optional[Dict[str, torch.Tensor]] = None,
                     batch_cat: Optional[Dict[str, torch.Tensor]] = None,
                     time=None,
                     event=None):
        self.vision.eval()
        with torch.no_grad():
            vis = self.vision(images)  # [B, feat_dim] (e.g. 2048 for resnet50)

       # Concat vision features with clinical features
        if self.use_embeddings or self.use_cont_projection:
            clin = self._build_clinical(batch_cont, batch_cat)
        else:
            clin = combined
        z = torch.cat([vis, clin], dim=-1)  # [B, feat_dim + C_clin]

        # Feed features through MLP
        z = self.mlp(z)  # [B, d_model]

        loss = self.head.nllloss(z, time, event)
        return loss








if __name__ == "__main__":
    pass



