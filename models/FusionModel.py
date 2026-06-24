from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import math
import torch.nn.functional as F
import pandas as pd
import timm
import torch
from einops import rearrange, repeat
from monai.data import DataLoader
from torch import nn

from config import Config
from create_pseudo_report.create_clinical_encoding import compute_clinical_stats
from dataset.hip_dataset import FusionDataset
from models.dctm import get_model
from models.dctm_refactored import get_model_2
from utils import get_train_val_ids, cast_columns


@dataclass
class ClinicalSpec:
    continuous: List[str]  # age weight height
    categorical: Dict[str, int]  # smoke, drink, hip50
    d_model: int = 512  # 144 # 512
    d_name: int = 32  # 16 # 32
    d_value: int = 480  # 128 #480
    use_missing_token: bool = True


class ClinicalTokenizer(nn.Module):

    def __init__(self, spec: ClinicalSpec, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.spec = spec

        # name embeddings
        self.name_embeds = nn.ModuleDict({
            f: nn.Embedding(1, spec.d_name) for f in (spec.continuous + list(spec.categorical.keys()))
        })

        self.token_names = [f for f in (spec.continuous + list(spec.categorical.keys()))]

        # Continuous value embeddings
        self.cont_proj = nn.ModuleDict({
            f: nn.Linear(1, spec.d_value) for f in spec.continuous
        })

        self.cat_embeds = nn.ModuleDict()
        for f, vocab in spec.categorical.items():
            n = vocab + (1 if spec.use_missing_token else 0)
            self.cat_embeds[f] = nn.Embedding(n, spec.d_value)

        # Optionaler Missing-Vektor für kontinuierliche Werte
        if spec.use_missing_token:
            self.missing_value = nn.Parameter(torch.zeros(spec.d_value))
            nn.init.normal_(self.missing_value, std=0.02)

    def forward(
            self,
            batch_cont: Dict[str, torch.Tensor],  # {feat: [B]} float32 (z-normed), NaN erlaubt
            batch_cat: Dict[str, torch.Tensor],  # {feat: [B]} int64 (0..vocab-1), -1 für missing
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
          tokens: [B, N_clin, d_model]
          mask:   [B, N_clin]  (True=valid, False=padding/missing-hard)
        """
        B = None
        tokens = []
        masks = []

        # continuous
        for f in self.spec.continuous:
            x = batch_cont[f].unsqueeze(-1)  # [B,1]
            B = x.size(0) if B is None else B
            name = self.name_embeds[f](torch.zeros(B, 1, dtype=torch.long, device=x.device)).squeeze(1)  # [B,d_name]
            is_nan = torch.isnan(x).squeeze(-1)  # [B]
            x = torch.nan_to_num(x, nan=0.0)
            # assert x.dtype == torch.float32, f"expected torch.float32 but got {x.dtype}"
            try:
                assert x.dtype == torch.float32, f"expected torch.float32 but got {x.dtype}"
            except AssertionError:
                print("x:", x, f)
                raise
            value = self.cont_proj[f](x)  # [B,d_value]
            if self.spec.use_missing_token:
                value = torch.where(
                    is_nan.unsqueeze(-1),
                    self.missing_value.unsqueeze(0).expand_as(value),
                    value
                )
            tok = torch.cat([name, value], dim=-1)  # [B, d_model]
            tokens.append(tok)
            masks.append(~is_nan)  # missing -> False

        # categorical
        for f, emb in self.cat_embeds.items():
            idx = batch_cat[f].clone()  # [B]
            B = idx.size(0) if B is None else B
            name = self.name_embeds[f](torch.zeros(B, 1, dtype=torch.long, device=idx.device)).squeeze(1)
            if self.spec.use_missing_token:
                # map -1 (missing) -> 0, sonst +1 (verschiebt echte Klassen)
                miss = (idx < 0)
                idx = torch.where(miss, torch.zeros_like(idx), idx + 1)
            value = emb(idx)  # [B, d_value]
            tok = torch.cat([name, value], dim=-1)  # [B, d_model]
            tokens.append(tok)
            masks.append(
                ~(idx == 0) if self.spec.use_missing_token else torch.ones(B, dtype=torch.bool, device=idx.device))

        clin_tokens = torch.stack(tokens, dim=1)  # [B, N_clin, d_model]
        clin_mask = torch.stack(masks, dim=1)  # [B, N_clin]
        return clin_tokens, clin_mask


class VisionResampler(nn.Module):
    def __init__(self,
                 model_name: str = "vit_base_patch16_224",
                 pretrained=True,
                 d_model: int = 512,
                 n_queries: int = 48,
                 n_heads: int = 8,
                 n_layers: int = 2,
                 grid_hw=None):
        super().__init__()
        self.vit = timm.create_model(model_name, pretrained=pretrained, num_classes=0)  # returns features
        self.vit_dim = self.vit.num_features
        self.proj_in = nn.Linear(self.vit_dim, d_model)

        if grid_hw is None:
            self.grid_h, self.grid_w = self._auto_grid(n_queries)  # z.B. 6x8 für 48
        else:
            self.grid_h, self.grid_w = grid_hw
            assert (
                    self.grid_h * self.grid_w == n_queries
            ), f"grid_hw={grid_hw} passt nicht zu n_queries={n_queries}"

        self.queries = nn.Parameter(torch.randn(n_queries, d_model))

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model,
                                                   nhead=n_heads,
                                                   batch_first=True,
                                                   norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

    def forward(self, images: torch.Tensor,
                return_meta: bool = False,
                return_patches: bool = False,
                ):
        """
        images: [B, 3, H, W]
        returns: [B, N_vis, d_model]
        """
        x = self.vit.forward_features(images)  # [B, T_vit, vit_dim] (timm gibt seq oder map -> hier seq)

        patch_hw = None

        if x.dim() == 4:
            # CNN-Featuremap: (B, C, h, w) -> Tokens (B, h*w, C)
            B, C, h, w = x.shape
            patch_hw = (h, w)
            x = rearrange(x, "b c h w -> b (h w) c")
        elif x.dim() == 3:
            # ViT-Seq: (B, T, C), meistens mit CLS an Index 0
            B, T, C = x.shape
            if T > 1:
                num_patches = T - 1  # 1 CLS + patches
                s = int(num_patches ** 0.5)
                if s * s == num_patches:
                    patch_hw = (s, s)
                # falls kein Quadrat -> patch_hw bleibt None
                # CLS wegwerfen, nur Patches behalten:
                x = x[:, 1:, :]
            else:
                # kein CLS oder nur 1 Token -> behandeln wie 1 Patch
                patch_hw = None
        else:
            raise ValueError(f"Unerwartete Shape von vit.forward_features: {x.shape}")

        x = self.proj_in(x)  # [B, T_vit, d_model]
        B = x.size(0)
        q = repeat(self.queries, "n d -> b n d", b=B)  # [B, N_vis, d_model]
        # Cross-Attention-Light: concat queries + vision, transformer mischt Infos in den Queries
        inp = torch.cat([q, x], dim=1)  # [B, N_vis + T_vit, d_model]
        enc = self.encoder(inp)  # gleiche Dim
        resampled = enc[:, :self.queries.size(0), :]  # nur die Query-Positionen

        if not (return_meta or return_patches):
            return resampled

        meta = {
            "grid_hw": (self.grid_h, self.grid_w),  # z.B. (6,8)
            "patch_hw": patch_hw,  # z.B. (14,14) bei ViT
            "n_patches": x.size(1),
        }

        if return_patches:
            return resampled, x, meta
        else:
            return resampled, meta

    @staticmethod
    def _auto_grid(n: int) -> tuple[int, int]:
        """
        Wählt automatisch ein (H,W)-Grid für n Queries,
        sodass H*W=n und |H-W| minimal ist.
        Beispiel: n=48 -> (6,8)
        """
        best_h, best_w = 1, n
        best_diff = n
        for h in range(1, int(math.sqrt(n)) + 1):
            if n % h == 0:
                w = n // h
                diff = abs(h - w)
                if diff < best_diff:
                    best_diff = diff
                    best_h, best_w = h, w
        return best_h, best_w


class CrossAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model)
        )
        self.ln2 = nn.LayerNorm(d_model)

    def forward(self, q_tokens: torch.Tensor, kv_tokens: torch.Tensor, kv_mask: Optional[torch.Tensor] = None,
                return_attn: bool = False):
        """
        q_tokens: [B, Tq, d]
        kv_tokens:[B, Tk, d]
        kv_mask:  [B, Tk]  True=valid, False=pad
        """
        # MultiHeadAttention erwartet attn_mask (Tq,Tk) oder key_padding_mask (B,Tk) -> verwenden key_padding_mask
        x = q_tokens

        need_weights = return_attn
        avg = False if return_attn else True

        x2, attn = self.attn(x,
                             kv_tokens,
                             kv_tokens,
                             key_padding_mask=(~kv_mask) if kv_mask is not None else None,
                             need_weights=need_weights,
                             average_attn_weights=avg)

        x = self.ln1(x + x2)
        x = self.ln2(x + self.ffn(x))

        if return_attn:
            return x, attn
        return x


class FusionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln_s1 = nn.LayerNorm(d_model)
        self.ln_s2 = nn.LayerNorm(d_model)
        self.ln_3 = nn.Linear(d_model, d_model)

        self.cross_clin = CrossAttention(d_model, n_heads)
        self.cross_vis = CrossAttention(d_model, n_heads)

    def forward(self, prog: torch.Tensor,
                clin: torch.Tensor,
                clin_mask: torch.Tensor,
                vis: torch.Tensor,
                return_attn: bool = False):
        # Self-Attention nur auf [PROG] (T=1, ist hier eher no-op, aber konsistent)

        attn_dict = {} if return_attn else None

        need_weights = return_attn
        avg = False if return_attn else True

        x = prog
        x2, self_attn_w = self.self_attn(x, x, x
                                         , need_weights=need_weights,
                                         average_attn_weights=avg)

        x = self.ln_s1(x + x2)
        x = self.ln_s2(x + F.gelu(self.ln_3(x)))
        # x = self.ln_s2(x + F.gelu(nn.Linear(x.size(-1), x.size(-1), device=x.device)(x)))  # kleine FFN

        # Cross-Attention nacheinander
        x = self.cross_clin(x, clin, clin_mask)
        x = self.cross_vis(x, vis, kv_mask=None)

        # Cross-Attention: prog -> clin
        if return_attn:
            x, clin_attn_w = self.cross_clin(x, clin, clin_mask, return_attn=True)
        else:
            #x = self.cross_clin(x, clin, clin_mask, return_attn=False)
            clin_attn_w = None

        # Cross-Attention: prog -> vis
        if return_attn:
            x, vis_attn_w = self.cross_vis(x, vis, kv_mask=None, return_attn=True)
        else:
            #x = self.cross_vis(x, vis, kv_mask=None, return_attn=False)
            vis_attn_w = None

        if return_attn:
            attn_dict["self"] = self_attn_w  # [B, n_heads, 1, 1]
            attn_dict["clin"] = clin_attn_w  # [B, n_heads, 1, N_clin]
            attn_dict["vis"] = vis_attn_w  # [B, n_heads, 1, N_vis]
            return x, attn_dict

        return x


class MultiModalFractureModel(nn.Module):
    def __init__(self, clin_spec: ClinicalSpec, d_model=512, n_heads=8, n_fusion=3,
                 vision_name="vit_base_patch16_224", n_vis=48, task="cox", dctm_config: Dict | None = None):
        super().__init__()
        self.dctm_config = dctm_config
        self.task = task
        self.clin_tok = ClinicalTokenizer(clin_spec)
        self.vision = VisionResampler(vision_name, pretrained=True, d_model=d_model, n_queries=n_vis)
        self.prog_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.fusions = nn.ModuleList([FusionBlock(d_model, n_heads) for _ in range(n_fusion)])
        if task == "cox":
            self.head = nn.Linear(d_model, 1)  # log-risk
        elif task == "binary":
            self.head = nn.Linear(d_model, 1)  # logit
        elif task == 'dctm':
            self.head = get_model(**self.dctm_config)
        else:
            raise ValueError("task must be 'cox' or 'binary'")

    def forward(self,
                images,
                batch_cont: Dict[str, torch.Tensor],
                batch_cat: Dict[str, torch.Tensor],
                return_tokens=False,
                return_attn=False,
                time=None):

        # Vision
        if return_attn:
            vis, vis_meta = self.vision(images, return_meta=True)
        else:
            vis = self.vision(images)
            vis_meta = None  # [B, N_vis, d]

        clin, clin_mask = self.clin_tok(batch_cont, batch_cat)  # [B, N_clin, d], [B, N_clin]
        B = vis.size(0)
        prog = repeat(self.prog_token, "1 1 d -> b 1 d", b=B)  # [B,1,d]

        attn_all = [] if return_attn else None

        for blk in self.fusions:
            if return_attn:
                prog, attn = blk(prog, clin, clin_mask, vis, return_attn=True)
                attn_all.append(attn)
            else:
                prog = blk(prog, clin, clin_mask, vis, return_attn=False)  # [B,1,d]

        z = prog.squeeze(1)  # [B,d]

        if self.dctm_config:
            out = self.head(z, time).squeeze(-1)
        else:
            out = self.head(z).squeeze(-1)

        if return_tokens or return_attn:
            extras = {"vis": vis, "clin": clin, "prog": prog}
            if vis_meta is not None:
                extras["vis_meta"] = vis_meta
            if return_attn:
                extras["attn"] = attn_all
            return out, extras

        return out

    def forward_loss(self, images,
                     batch_cont: Dict[str, torch.Tensor],
                     batch_cat: Dict[str, torch.Tensor],
                     time=None,
                     event=None):
        vis = self.vision(images)  # [B, N_vis, d]
        clin, clin_mask = self.clin_tok(batch_cont, batch_cat)  # [B, N_clin, d], [B, N_clin]
        B = vis.size(0)
        prog = repeat(self.prog_token, "1 1 d -> b 1 d", b=B)  # [B,1,d]

        for blk in self.fusions:
            prog = blk(prog, clin, clin_mask, vis)  # [B,1,d]

        z = prog.squeeze(1)  # [B,d]

        loss = self.head.nllloss(z, time, event)
        return loss


class MultiModalFractureDCTMModel(nn.Module):
    def __init__(self, clin_spec: ClinicalSpec, d_model=512, n_heads=8, n_fusion=3,
                 vision_name="vit_base_patch16_224", n_vis=48, task="cox", dctm_config: Dict | None = None):
        super().__init__()
        self.dctm_config = dctm_config
        self.clin_tok = ClinicalTokenizer(clin_spec)
        self.vision = VisionResampler(vision_name, pretrained=True, d_model=d_model, n_queries=n_vis)
        self.prog_token = nn.Parameter(torch.randn(1, 1, d_model))
        self.fusions = nn.ModuleList([FusionBlock(d_model, n_heads) for _ in range(n_fusion)])

        self.dctm = get_model_2(**self.dctm_config)

    def forward(self, images, batch_cont: Dict[str, torch.Tensor], batch_cat: Dict[str, torch.Tensor],
                return_tokens=False, time=None):
        vis = self.vision(images)  # [B, N_vis, d]
        clin, clin_mask = self.clin_tok(batch_cont, batch_cat)  # [B, N_clin, d], [B, N_clin]
        B = vis.size(0)
        prog = repeat(self.prog_token, "1 1 d -> b 1 d", b=B)  # [B,1,d]

        for blk in self.fusions:
            prog = blk(prog, clin, clin_mask, vis)  # [B,1,d]

        z = prog.squeeze(1)  # [B,d]
        out = self.dctm(z, time)
        if return_tokens:
            return out, {"vis": vis, "clin": clin, "prog": prog}
        return out

class TextEncoderDCTM(nn.Module):
    def __init__(self, clin_spec: ClinicalSpec,
                 d_model=512,
                 nhead=8,
                 dim_feedforward=2048,
                 dropout=0.1,
                 num_layers=6,
                 dctm_config: Dict | None = None
                 ):
        super().__init__()
        self.clin_tok = ClinicalTokenizer(clin_spec)
        # Initialize embeddings and other parameters here

        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls, std=0.02)

        # Transformer-Encoder (batch_first=True macht (B, S, D))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        # Kopf für die Klassifikation nur vom letzten Token (CLS am Ende)
        self.norm = nn.LayerNorm(d_model)
        self.head = get_model(**dctm_config)

    def forward(self, batch_cont: Dict[str, torch.Tensor],
                batch_cat: Dict[str, torch.Tensor],
                time=None):  # [B, N_vis, d]

        clin, clin_mask = self.clin_tok(batch_cont, batch_cat)  # [B, N_clin, d], [B, N_clin]
        B = clin.size(0)
        cls_tok = repeat(self.cls, "1 1 d -> b 1 d", b=B)  # [B,1,d]
        x = torch.cat([cls_tok, clin], dim=1)
        clin_mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=clin_mask.device), clin_mask], dim=1)
        clin_mask = ~clin_mask
        x = self.encoder(x, src_key_padding_mask=clin_mask)  # (B, S+1, D)

        # Repräsentation des letzten Tokens (CLS)
        cls_repr = x[:, 0, :]
        out = self.head(cls_repr, time)
        return out

    def forward_loss(self,
                     batch_cont: Dict[str, torch.Tensor],
                     batch_cat: Dict[str, torch.Tensor],
                     time=None,
                     event=None):  # [B, N_vis, d]

        clin, clin_mask = self.clin_tok(batch_cont, batch_cat)  # [B, N_clin, d], [B, N_clin]
        B = clin.size(0)
        cls_tok = repeat(self.cls, "1 1 d -> b 1 d", b=B)  # [B,1,d]
        x = torch.cat([cls_tok, clin], dim=1)  # (B, S+1, D)
        clin_mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=clin_mask.device), clin_mask], dim=1)

        clin_mask = ~clin_mask
        # invert mask for transformer
        # clin_mask = clin_mask[]

        x = self.encoder(x, src_key_padding_mask=clin_mask)  # (B, S+1, D)

        # Repräsentation des letzten Tokens (CLS)
        cls_repr = x[:, 0, :]

        loss = self.head.nllloss(cls_repr, time, event)
        return loss
