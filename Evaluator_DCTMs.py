import os
from os.path import join
from typing import Optional

import numpy as np
import pandas as pd
import torch
import tqdm
import torch.nn.functional as F
from lifelines import KaplanMeierFitter
from matplotlib import pyplot as plt
from monai.data import DataLoader
from torchvision.models import resnet50, ResNet50_Weights

from create_pseudo_report.create_clinical_encoding import compute_clinical_stats, normalize_time
from dataset.hip_dataset import FusionDataset, DLBLDataset
from models.FusionModel import ClinicalSpec, TextEncoderDCTM, MultiModalFractureModel
from models.VisionTimmMoswl import VisionTimmTransformer
from models.dctm import c_index_t, DCTM_general, DCTM_baseline, DCTM_general_shift, DCTM_general_shift_scale
# from models.dl_baseline_model_old import DLBaselineModel
from models.dl_baseline_model import DLBaselineModel
from utils import preprocess_df, get_device


class EvaluatorFusionModelDCTM:

    def __init__(self,
                 base_config):
        self.base_config = base_config

        dl_cfg = getattr(self.base_config.model, "dl_baseline", None)
        self.dl_use_embeddings = bool(getattr(dl_cfg, "use_embeddings", False)) if dl_cfg else False
        self.dl_use_cont_projection = bool(getattr(dl_cfg, "use_cont_projection", False)) if dl_cfg else False
        self.dl_use_batch_inputs = self.dl_use_embeddings or self.dl_use_cont_projection

        df = pd.read_csv(self.base_config.train_dataset_file)
        df = preprocess_df(df, impute=self.base_config.impute)
        self.min_time, self.max_time = normalize_time(df)
        # 6, 8521

        self.device = get_device(self.base_config.device_nr)

        self.heatmap_dir = join('results', 'attention', 'heatmaps')
        os.makedirs(self.heatmap_dir, exist_ok=True)

    def build_model(self) -> Optional[torch.nn.Module]:
        clinical_spect = ClinicalSpec(
            continuous=self.base_config.data.continuous,
            categorical=self.base_config.data.categorical._to_dict(),
            # d_model=128,  # 144 # 512
            # d_name=32,  # 16 # 32
            # d_value=96,  # 128 #480
        )

        if self.base_config.trainer.image_only:
            model = VisionTimmTransformer(self.base_config.model.dctm._to_dict())
        elif self.base_config.trainer.text_only:
            model = TextEncoderDCTM(dctm_config=self.base_config.model.dctm._to_dict(),
                                    clin_spec=clinical_spect,
                                    **self.base_config.model.text_encoder.params._to_dict())
        elif self.base_config.trainer.fusion:
            model = MultiModalFractureModel(clinical_spect,
                                            d_model=self.base_config.model.fusion.d_model,
                                            n_heads=self.base_config.model.fusion.n_heads,
                                            n_fusion=self.base_config.model.fusion.num_cross_attention_layers,
                                            vision_name="vit_base_patch16_224",
                                            n_vis=self.base_config.model.fusion.n_vis,
                                            task=self.base_config.task,
                                            dctm_config=self.base_config.model.dctm._to_dict())
        elif self.base_config.trainer.dlbaseline:
            dl_cfg = getattr(self.base_config.model, "dl_baseline", None)
            use_embeddings = bool(getattr(dl_cfg, "use_embeddings", False)) if dl_cfg else False
            cat_emb_dim = getattr(dl_cfg, "cat_emb_dim", 4) if dl_cfg else 4
            use_cont_projection = bool(getattr(dl_cfg, "use_cont_projection", False)) if dl_cfg else False
            cont_proj_dim = getattr(dl_cfg, "cont_proj_dim", 4) if dl_cfg else 4
            cont_keys = self.base_config.data.continuous
            cat_sizes = self.base_config.data.categorical._to_dict()
            n_clinical_features = len(cont_keys) + len(cat_sizes)
            model = DLBaselineModel(
                d_model=self.base_config.model.dctm.F,
                n_clinical_features=n_clinical_features,
                model=resnet50,
                weights=ResNet50_Weights.DEFAULT,
                task="dctm",
                dctm_config=self.base_config.model.dctm._to_dict(),
                use_embeddings=use_embeddings,
                cont_keys=cont_keys,
                cat_sizes=cat_sizes,
                cat_emb_dim=cat_emb_dim,
                use_cont_projection=use_cont_projection,
                cont_proj_dim=cont_proj_dim)
        else:
            raise ValueError("Please specify one of image_only, text_only, or fusion mode.")

        weights = self.base_config.model.checkpoint_path
        weights = torch.load(weights, map_location=self.device)
        print(f"Loading weights from {weights}")
        model.load_state_dict(weights['model_state'])

        return model.to(self.device)

    def get_test_dataset(self):

        continuous = self.base_config.data.continuous
        categorical = [k for k, _ in self.base_config.data.categorical._to_dict().items()]

        df = pd.read_csv(self.base_config.test_dataset_file)  # [:100]
        df = preprocess_df(df, continuous=continuous, categorical=categorical, impute=self.base_config.impute)

        # df = df[df['V1HIPI'] == 1]

        df_train_val = pd.read_csv(self.base_config.train_dataset_file)
        df_train_val = preprocess_df(df_train_val, continuous=continuous, categorical=categorical,
                                     impute=self.base_config.impute)

        # Get train stats
        train_df = df_train_val[df_train_val['use'] == 'train']
        val_df = df_train_val[df_train_val['use'] == 'val']

        stats = compute_clinical_stats(train_df)

        # normalize test set
        for col in continuous:
            mu, sd = stats[col]
            df[col] = (df[col] - mu) / sd
            val_df[col] = (val_df[col] - mu) / sd

        if self.base_config.trainer.dlbaseline:
            test_dataset = DLBLDataset(df, config=self.base_config)
        else:
            test_dataset = FusionDataset(df, config=self.base_config)
        test_loader = DataLoader(test_dataset.create_val_set(), batch_size=1, num_workers=16, shuffle=False)

        return test_loader

    @torch.no_grad()
    def S_t(self, x, t, eps=1e-12):
        if isinstance(self.model, DCTM_baseline):
            z = self.model(t)
        else:
            z = self.model(x, t)

        logS = self.model.family.logsurv(z)  # stabil
        S = torch.exp(logS)
        return torch.clamp(S, eps, 1.0)

    @torch.no_grad()
    def _forward_and_loss(self, batch):

        if self.base_config.trainer.text_only:
            img = torch.randn(1, 3, 224, 224)  # dummy image for text only mode
        else:
            img = batch['img'].float().to(self.device)  # [B, C, H, W]

        batch_id = batch['id']

        batch_cont = batch['continues']  # [B, 3]

        batch_cont = {k: v.to(self.device) for k, v in batch_cont.items()}
        batch_cat = {k: v.to(self.device) for k, v in batch['categorical'].items()}

        time, event = (batch['time'].to(self.device), batch['event'].to(self.device))

        time = (time - self.min_time) / (self.max_time - self.min_time)
        time = time.float()

        # Get all time horizons
        horizons = self.base_config.horizons

        # Norm Time Horizons between 0 and 1
        norm_horizons = [(float(h) - self.min_time) / (self.max_time - self.min_time) for h in horizons]

        batch_size = time.shape[0]
        preds_per_h = []
        survial_per_h = []

        # Prediction for all horizons separately, shape [B, num_horizons]
        if self.base_config.trainer.image_only:
            for h in norm_horizons:
                t_arr = np.full((batch_size,), h, dtype=np.float32)
                out_h = self.model(img, time=t_arr)
                preds_per_h.append(torch.as_tensor(out_h).squeeze(-1).to(self.device))
            out = torch.cat([p.unsqueeze(0) for p in preds_per_h], dim=0)
            loss = self.model.forward_loss(img, time=time.cpu().numpy(), event=event)
        elif self.base_config.trainer.dlbaseline:
            if self.dl_use_batch_inputs:
                batch_cont = {k: v.to(self.device) for k, v in batch['continues'].items()}
                batch_cat = {k: v.to(self.device) for k, v in batch['categorical'].items()}
                for h in norm_horizons:
                    t_arr = np.full((batch_size,), h, dtype=np.float32)
                    out_h = self.model(img, batch_cont=batch_cont, batch_cat=batch_cat, time=t_arr)  # [B, 1]
                    preds_per_h.append(torch.as_tensor(out_h).squeeze(-1).to(self.device))
                out = torch.cat([p.unsqueeze(0) for p in preds_per_h], dim=0)
                loss = self.model.forward_loss(img, batch_cont=batch_cont, batch_cat=batch_cat,
                                               time=time.cpu().numpy(), event=event)
            else:
                batch_combined = batch['combined'].float().to(self.device)
                for h in norm_horizons:
                    t_arr = np.full((batch_size,), h, dtype=np.float32)
                    out_h = self.model(img, batch_combined, time=t_arr)  # [B, 1]
                    preds_per_h.append(torch.as_tensor(out_h).squeeze(-1).to(self.device))
                out = torch.cat([p.unsqueeze(0) for p in preds_per_h], dim=0)
                loss = self.model.forward_loss(img, batch_combined, time=time.cpu().numpy(), event=event)
        elif self.base_config.trainer.text_only:
            for h in norm_horizons:
                t_arr = np.full((batch_size,), h, dtype=np.float32)
                out_h = self.model(batch_cont, batch_cat, time=t_arr)
                preds_per_h.append(torch.as_tensor(out_h).squeeze(-1).to(self.device))
            out = torch.cat([p.unsqueeze(0) for p in preds_per_h], dim=0)
            loss = self.model.forward_loss(batch_cont, batch_cat, time=time.cpu().numpy(), event=event)
        else:
            for h in norm_horizons:
                t_arr = np.full((batch_size,), h, dtype=np.float32)
                out_h = self.model(img, batch_cont, batch_cat, time=t_arr)
                preds_per_h.append(torch.as_tensor(out_h).squeeze(-1).to(self.device))
                survival = self.predict_survival(out_h)
                survial_per_h.append(torch.as_tensor(survival).squeeze(-1))
                if event == 1 and self.base_config.attn_mask:
                    extras = self.get_attn_mask(img, batch_cont, batch_cat, time=t_arr)
                    attn_masks = extras['attn']  # Liste pro FusionBlock

                    blk0_clin = attn_masks[0]["clin"]  # [B, n_heads, 1, N_clin]
                    # Batch-Index 0, Heads mitteln, Tq=1 rausnehmen
                    weights_clin = blk0_clin[0].mean(dim=0)[0]

                    # self.plot_clinical_attention(attn_masks, show=True)
                    # self.plot_vision_attention(attn_masks, show=True)

                    self.show_prog_vis_attention_overlay_torch(img, extras, alpha=0.2, save_path=self.heatmap_dir,
                                                               name=f'attn_mask_{batch_id}.png')
                    attn_masks[0]["clin"] = weights_clin
            out = torch.cat([p.unsqueeze(0) for p in preds_per_h], dim=0)
            survival_out = torch.cat([s.unsqueeze(0) for s in survial_per_h], dim=0)
            loss = self.model.forward_loss(img, batch_cont, batch_cat, time=time.cpu().numpy(), event=event)

        if self.base_config.attn_mask:
            return loss, out, time, event, horizons, weights_clin
        if survial_per_h:
            return loss, out, time, event, horizons, survival_out
        return loss, out, time, event, horizons,

    @torch.no_grad()
    def get_attn_mask(self, img, batch_cont, batch_cat, time):
        self.model.eval()
        out, extras = self.model(
            img,
            batch_cont,
            batch_cat,
            time=time,
            return_tokens=True,
            return_attn=True
        )

        # attn_all = extras['path']
        return extras
        # self.plot_clinical_attention(attn_all)
        # self.plot_vision_attention(attn_all)

    @torch.no_grad()
    def predict_survival(self, z):
        """
        x: Tensor (B, F)
        time: np.ndarray (B,) or (B,1) or a scalar
        returns: survival probabilities S(t|x), Tensor (B,)
        """
        with torch.no_grad():
            cdf = self.model.head.family.cdf(z)  # F(h(t|x))
            surv = 1.0 - cdf  # S(t|x)
        return surv

    def estimate_censoring_km(self, times, events):
        """
         times: (n,)
         events: (n,) 1=event,0=censored
            returns: fitted KaplanMeierFitter
         """
        censoring_events = 1 - events  # 1 = censored
        km = KaplanMeierFitter()
        km.fit(durations=times, event_observed=censoring_events)
        return km

    def brier_score_at_t(self, t, times, events, S_hat_t, km_cens):
        """
        t: Skalar (Originalzeit)
        times, events: Arrays (n,)
        S_hat_t: Array (n,) – predicted Survival S_hat_i(t)
        km_cens: KM-Fitter für Zensierung (G_hat)
        """
        n = len(times)
        # Y_i(t) = 1(T_i > t)
        Y = (times > t).astype(float)

        # G_hat für T_i und t
        G_t = np.clip(km_cens.survival_function_at_times(t).values[0], 1e-6, 1.0)
        G_T = np.clip(km_cens.survival_function_at_times(times).values, 1e-6, 1.0)

        weights = np.zeros(n)

        # Fall 1: T_i <= t
        mask1 = (times <= t)
        # Nur nicht-zensiert liefern Info
        mask1_event = mask1 & (events == 1)
        weights[mask1_event] = 1.0 / G_T[mask1_event]
        # Zensierte mit T_i <= t bekommen 0 (= kein Gewicht)

        # Fall 2: T_i > t -> noch unter Risiko
        mask2 = (times > t)
        weights[mask2] = 1.0 / G_t

        # Brier Score
        bs = np.mean(weights * (Y - S_hat_t) ** 2)
        return bs

    def predict_survival_curve(self, model, x, t_grid):
        """
        x: (B,F)
        t_grid: np.ndarray (K,), in [0,1] skaliert
        Rückgabe: (B,K) Survivalwerte
        """
        model.eval()
        with torch.no_grad():
            # Zeitbasis einmal bauen
            basis = model._make_time_basis(t_grid).to(x.device)  # (K, P+1)

            # Koeffizienten abhängig vom Modell
            if isinstance(model, DCTM_general):
                inp = model.linear(x)  # (B, P+1)
                coeffs = model.coeffs(inp)  # (B, P+1)
                z = torch.matmul(coeffs, basis.T)  # (B,K)
            elif isinstance(model, DCTM_baseline):
                coeffs = model.coeffs(model.w_basis)  # (1,P+1)
                coeffs = coeffs.repeat(x.size(0), 1)  # (B,P+1)
                z = torch.matmul(coeffs, basis.T)  # (B,K)
            elif isinstance(model, DCTM_general_shift):
                coeffs = model.coeffs(model.w_basis).repeat(x.size(0), 1)
                z = torch.matmul(coeffs, basis.T)
                shift = model.w_input(x).squeeze(1).unsqueeze(1)  # (B,1)
                z = z + shift
            elif isinstance(model, DCTM_general_shift_scale):
                coeffs = model.coeffs(model.w_basis).repeat(x.size(0), 1)
                z = torch.matmul(coeffs, basis.T)
                shift = model.wshift_input(x).squeeze(1).unsqueeze(1)
                scale = torch.nn.functional.softplus(model.wscale_input(x)).squeeze(1).unsqueeze(1)
                z = z * scale + shift
            else:
                raise NotImplementedError

            cdf = model.family.cdf(z)  # (B,K)
            surv = 1.0 - cdf
        return surv.cpu().numpy()

    def integrated_brier_score(self, model, x, times, events, t_grid, t_max):
        """
        model: trainiertes DCTM-Modell
        x: Torch-Tensor (n,F)
        times, events: numpy Arrays (n,)
        t_grid: numpy Array (K,) in Originalzeit
        t_max: Obergrenze τ, typischerweise max(t_grid)
        """
        # Schritt 1: Zensierungs-KM
        km_cens = self.estimate_censoring_km(times, events)

        # Schritt 2: Survival für alle t_grid vorhersagen
        # Zuerst t in [0,1] skalieren für das Modell
        t_scaled = t_grid / t_max
        S_hat = self.predict_survival_curve(model, x, t_scaled)  # (n,K)

        # Schritt 3: Brier Score für jedes t_k
        bs_values = []
        for k, t in enumerate(t_grid):
            S_hat_t = S_hat[:, k]
            bs = self.brier_score_at_t(t, times, events, S_hat_t, km_cens)
            bs_values.append(bs)
        bs_values = np.array(bs_values)

        # Schritt 4: Trapezregel
        tau = t_max
        # Sicherstellen, dass t_grid sortiert ist
        order = np.argsort(t_grid)
        t_sorted = t_grid[order]
        bs_sorted = bs_values[order]

        ibs = 0.0
        for i in range(len(t_sorted) - 1):
            dt = t_sorted[i + 1] - t_sorted[i]
            ibs += 0.5 * (bs_sorted[i] + bs_sorted[i + 1]) * dt
        ibs /= tau

        return ibs, t_sorted, bs_sorted

    def plot_clinical_attention_2(self, weights_clin, save_path=None, show=False):  # [N_clin]

        clin_names = self.model.clin_tok.token_names

        plt.figure(figsize=(8, 2))
        plt.imshow(weights_clin.unsqueeze(0).cpu().numpy(), aspect="auto")
        plt.yticks([0], ["Prog→CRF"])
        plt.xticks(range(len(clin_names)), clin_names, rotation=90)
        plt.colorbar(label="Attention")
        # plt.xlabel("klinischer Token-Index")
        # plt.title("CLS/prog Attention auf klinische Tokens (Block 0)")
        plt.tight_layout()

        if save_path is not None:
            plt.savefig(save_path)
        if show:
            plt.show()
        plt.clf()

    def plot_clinical_attention(self, attn_all, save_path=None, show=False):
        blk0_clin = attn_all[0]["clin"]  # [B, n_heads, 1, N_clin]
        # Batch-Index 0, Heads mitteln, Tq=1 rausnehmen
        weights_clin = blk0_clin[0].mean(dim=0)[0]  # [N_clin]

        clin_names = self.model.clin_tok.token_names

        plt.figure(figsize=(8, 2))
        plt.imshow(weights_clin.unsqueeze(0).cpu().numpy(), aspect="auto")
        plt.yticks([0], ["prog→clin"])
        plt.xticks(range(len(clin_names)), clin_names, rotation=90)
        plt.colorbar(label="Attention")
        plt.xlabel("klinischer Token-Index")
        plt.title("CLS/prog Attention auf klinische Tokens (Block 0)")
        plt.tight_layout()

        if save_path is not None:
            plt.savefig(save_path)
        if show:
            plt.show()
        plt.clf()

    @staticmethod
    def show_prog_vis_attention_overlay_torch(
            images: torch.Tensor,
            extras: dict,
            batch_idx: int = 0,
            block_idx: int = 0,
            head_agg: str = "mean",  # "mean" oder "max"
            alpha: float = 0.5,
            denormalize: bool = True,
            cmap: str = "jet",
            save_path=None,
            name: str = "prog_vis_attention_overlay.png"
    ):
        """
        images: [B, 3, H, W]  (wie ins Modell gegeben)
        extras: Dict aus MultiModalFractureModel(..., return_attn=True, return_tokens=True)
            - extras["attn"]: List[Dict] pro FusionBlock
            - extras["vis_meta"]["grid_hw"]: (Hq, Wq) für vis-Tokens
        batch_idx: Index des Bildes im Batch
        block_idx: Index des FusionBlocks (0..n_fusion-1)
        """

        device = images.device

        # Falls deine Bilder ImageNet-normalisiert sind:
        IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

        attn_all = extras["attn"]
        vis_meta = extras["vis_meta"]
        Hq, Wq = vis_meta["grid_hw"]  # z.B. (6, 8)

        # ---------- Bild vorbereiten (reine Torch-Ops) ----------
        img = images[batch_idx:batch_idx + 1]  # [1,3,H,W]

        if denormalize:
            mean = IMAGENET_MEAN.to(device)
            std = IMAGENET_STD.to(device)
            img = img * std + mean

        img = img.clamp(0.0, 1.0)  # [1,3,H,W]

        # ---------- Attention: prog -> vis ----------
        # Shape: [B, n_heads, 1, N_vis]
        blk_vis = attn_all[block_idx]["vis"][batch_idx]  # [n_heads, 1, N_vis]

        if head_agg == "mean":
            # Mittel über Heads
            weights = blk_vis.mean(dim=0)[0]  # [N_vis]
        elif head_agg == "max":
            weights = blk_vis.max(dim=0).values[0]  # [N_vis]
        else:
            raise ValueError(f"head_agg '{head_agg}' unbekannt, nutze 'mean' oder 'max'.")

        # ---------- 2D-Grid & Normalisierung (Torch) ----------
        attn_map = weights.view(1, 1, Hq, Wq)  # [1,1,Hq,Wq]

        attn_min = attn_map.min()
        attn_map = attn_map - attn_min
        attn_max = attn_map.max()
        attn_map = attn_map / (attn_max + 1e-8)  # [0,1]

        # ---------- Upsampling auf Bildgröße (Torch) ----------
        _, _, H, W = img.shape
        attn_up = F.interpolate(attn_map, size=(H, W), mode="bilinear", align_corners=False)  # [1,1,H,W]

        # ---------- Für matplotlib nach CPU/Numpy ----------
        img_np = img[0].permute(1, 2, 0).detach().cpu().numpy()  # [H,W,3]
        attn_np = attn_up[0, 0].detach().cpu().numpy()  # [H,W]

        # ---------- Plot: Bild + Heatmap ----------
        plt.figure(figsize=(5, 5))
        plt.imshow(img_np)
        plt.imshow(attn_np, alpha=alpha, cmap=cmap)
        plt.axis("off")
        # plt.title(f"prog→vis Attention (batch={batch_idx}, block={block_idx}, agg={head_agg})")
        plt.tight_layout()

        if save_path is not None:
            plt.savefig(join(save_path, name))

        # plt.show()
        plt.clf()

    def plot_vision_attention(self, attn_all, save_path=None, show=False):
        blk0_vis = attn_all[0]["vis"]  # [B, n_heads, 1, N_vis]
        weights_vis = blk0_vis[0].mean(dim=0)[0]  # [N_vis]

        # Wenn deine 48 Tokens z.B. auf ein 6x8-Grid gemappt werden:
        H, W = 8, 8
        attn_map = weights_vis.reshape(H, W).cpu().numpy()

        plt.figure(figsize=(4, 4))
        plt.imshow(attn_map, interpolation="nearest")
        plt.colorbar(label="Attention")
        plt.title("CLS/prog Attention auf visuelle Tokens (Block 0)")
        plt.axis("off")

        if save_path is not None:
            plt.savefig(save_path)
        if show:
            plt.show()

        plt.clf()

    def plot_vision_attention_2(self, extras, save_path=None, show=False):
        attn_all = extras["attn"]  # Liste pro FusionBlock
        vis_meta = extras["vis_meta"]

        blk0_vis = attn_all[0]["vis"]  # [B, n_heads, 1, N_vis]
        weights_vis = blk0_vis[0].mean(dim=0)[0]  # [N_vis] (Heads gemittelt, prog-Token=Index 0)

        Hq, Wq = vis_meta["grid_hw"]  # z.B. (6,8)

        attn_map = weights_vis.reshape(Hq, Wq).cpu().numpy()

    def run(self):
        self.model = self.build_model()
        test_loader = self.get_test_dataset()

        # set model to eval mode
        self.model.eval()

        preds = {key: [] for key in self.base_config.horizons}
        survs = {key: [] for key in self.base_config.horizons}
        gts = []
        ids = []
        times = []
        losses = []
        weights_clinical_masks = []

        pbar = tqdm.tqdm(test_loader, ncols=150)
        for batch in pbar:
            with torch.no_grad():
                if self.base_config.attn_mask:
                    loss, predictions, time_to_event, event, horizons, weights_clin = self._forward_and_loss(batch)
                    weights_clinical_masks.append(weights_clin)
                    survival_out = None
                elif self.base_config.trainer.fusion:
                    loss, predictions, time_to_event, event, horizons, survival_out = self._forward_and_loss(batch)
                else:
                    loss, predictions, time_to_event, event, horizons = self._forward_and_loss(batch)
                    survival_out = None

            id = batch['id'].cpu().tolist()
            losses.append(loss.item())
            ids.extend(id)
            gts.extend(event.cpu().tolist())

            for pred, horizon in zip(predictions, horizons):
                preds[horizon].append(pred.item())

            if survival_out is not None:
                for surv, horizon in zip(survival_out, horizons):
                    survs[horizon].append(surv.item())

            times.extend(time_to_event.cpu().tolist())

        # attn_mask_clin
        if self.base_config.attn_mask:
            # take the mean over all elements in weights_clinical_masks
            weights_clinical_mean = torch.stack(weights_clinical_masks).mean(dim=0)
            # save mean
            attn_out = join("results", "attention")
            os.makedirs(attn_out, exist_ok=True)
            torch.save({'attn_weights': weights_clinical_mean, 'names': self.model.clin_tok.token_names},
                       join(attn_out, "weights_clinical_mean.pt"))
            self.plot_clinical_attention_2(
                weights_clinical_mean,
                show=True,
                save_path=join(attn_out, "clinical_attention.svg"),
            )

        # check if nan in preds
        if self.base_config.data.side == 'both':
            df = pd.DataFrame({
                'ID': ids,
                'time': times,
                'loss': losses,
                'event': gts,
                # 'pred': preds,
                # 'horizon': [horizons[i] for i in range(len(horizons)) for _ in range(len(ids) // len(horizons))]
            })

            for horizon, vals in preds.items():
                df[f'pred_{horizon}'] = vals

            if survival_out is not None:
                for horizon, vals in survs.items():
                    df[f'surv_{horizon}'] = vals

            print('DF before', len(df))

            if self.base_config.trainer.fusion:
                df_aggregate = {
                    **{f'pred_{key}': 'max' for key in self.base_config.horizons},
                    **{f'surv_{key}': 'max' for key in self.base_config.horizons}
                }
            else:
                df_aggregate = {
                    f'pred_{key}': 'max' for key in self.base_config.horizons
                }
            df_aggregate['time'] = 'first'
            df_aggregate['event'] = 'max'

            df_group = df.groupby('ID').agg(df_aggregate).reset_index()

            norm_time = (3650 - self.min_time) / (self.max_time - self.min_time)

            print('C_index_10y:', c_index_t(risk=df_group['pred_3650'],
                                            true_time=df_group['time'],
                                            true_event=df_group['event'],
                                            time_horizon=norm_time))

            print('DF after', len(df_group))
        else:
            df_group = pd.DataFrame({
                'ID': ids,
                'time': times,
                'loss': losses,
                'event': gts,
                # 'pred': preds,
                # 'horizon': [horizons[i] for i in range(len(horizons)) for _ in range(len(ids) // len(horizons))]
            })

            for horizon, vals in preds.items():
                df_group[f'pred_{horizon}'] = vals

            if survival_out is not None:
                for horizon, vals in survs.items():
                    df_group[f'surv_{horizon}'] = vals

            norm_time = (3650 - self.min_time) / (self.max_time - self.min_time)

            print('C_index_10y:', c_index_t(risk=df_group['pred_3650'],
                                            true_time=df_group['time'],
                                            true_event=df_group['event'],
                                            time_horizon=norm_time))

        return df_group
