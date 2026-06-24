from os.path import join
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import tqdm
from lifelines.utils import concordance_index
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader
from torchvision.models import resnet50, ResNet50_Weights

from config import Config
from create_pseudo_report.create_clinical_encoding import normalize_time, compute_clinical_stats
from dataset.hip_dataset import DLBLDataset
from models.DeepSurv import NegativeLogLikelihood
from models.dl_baseline_model import DLBaselineModel
from trainer import AbstractTrainer
from utils import get_train_val_ids, cast_columns, preprocess_df
from models.dctm import c_index_t


class TrainerDLBaselineModel(AbstractTrainer):
    def __init__(self,
                 config: Config,
                 project: Optional[str] = None,
                 run_name: Optional[str] = None,
                 use_wandb: bool = True,
                 workdir: str = "./runs",
                 best_metric_name: str = "val/loss",
                 maximize_metric: bool = False, ):
        super().__init__(
            config,
            project,
            run_name,
            use_wandb,
            workdir,
            best_metric_name,
            maximize_metric)

        self.save_images = True
        dl_cfg = getattr(self.base_config.model, "dl_baseline", None)
        self.use_embeddings = bool(getattr(dl_cfg, "use_embeddings", False)) if dl_cfg else False
        self.cat_emb_dim = getattr(dl_cfg, "cat_emb_dim", 4) if dl_cfg else 4
        self.use_cont_projection = bool(getattr(dl_cfg, "use_cont_projection", False)) if dl_cfg else False
        self.cont_proj_dim = getattr(dl_cfg, "cont_proj_dim", 4) if dl_cfg else 4
        self.use_batch_inputs = self.use_embeddings or self.use_cont_projection

        df = pd.read_csv(self.base_config.dataset_file)
        df = preprocess_df(df,impute=self.base_config.impute)
        self.min_time, self.max_time = normalize_time(df)

    def build_model(self) -> Optional[torch.nn.Module]:
        cont_keys = self.base_config.data.continuous
        cat_sizes = self.base_config.data.categorical._to_dict()
        n_clinical_features = len(cont_keys) + len(cat_sizes)
        model = DLBaselineModel(
            d_model=self.base_config.model.clinical_spect.d_model,
            n_clinical_features=n_clinical_features,
            model=resnet50,
            weights=ResNet50_Weights.DEFAULT,
            task="dctm",
            dctm_config=self.base_config.model.dctm._to_dict(),
            use_embeddings=self.use_embeddings,
            cont_keys=cont_keys,
            cat_sizes=cat_sizes,
            cat_emb_dim=self.cat_emb_dim,
            use_cont_projection=self.use_cont_projection,
            cont_proj_dim=self.cont_proj_dim)

        return model.to(self.device)

    def prepare(self):
        """
        Modell, Loader, Optimizer, Scheduler, Criterion erstellen.
        """
        self.model = self.build_model().to(self.device)
        self.train_loader, self.valid_loader = self.build_dataloaders()
        self.optimizer = self.build_optimizer(self.model)
        self.scheduler = self.build_scheduler(self.optimizer)
        self.criterion = self.build_criterion()


    def build_dataloaders(self) -> Tuple[DataLoader, Optional[DataLoader]]:
        continuous = self.base_config.data.continuous
        categorical = [k for k, _ in self.base_config.data.categorical._to_dict().items()]

        df = pd.read_csv(self.base_config.dataset_file)
        df = preprocess_df(df, continuous=continuous, categorical=categorical, impute=self.base_config.impute)

        train_df = df[df['use'] == 'train']
        val_df = df[df['use'] == 'val']

        stats = compute_clinical_stats(train_df)

        for col in continuous:
            mu, sd = stats[col]
            train_df[col] = (train_df[col] - mu) / sd
            val_df[col] = (val_df[col] - mu) / sd

        train_dataset = DLBLDataset(train_df, config=self.base_config)
        val_dataset = DLBLDataset(val_df, config=self.base_config)

        train_loader = train_dataset.create_train_set()
        val_loader = val_dataset.create_val_set()

        train_loader = DataLoader(train_loader, batch_size=self.base_config.trainer.batch_size, shuffle=True,
                                  drop_last=True)
        val_loader = DataLoader(val_loader, batch_size=312, shuffle=False, drop_last=True)

        return train_loader, val_loader

    def build_optimizer(self, model: torch.nn.Module) -> torch.optim.Optimizer:
        return torch.optim.AdamW(model.parameters(), lr=self.base_config.optim.lr,
                                 weight_decay=self.base_config.optim.weight_decay)

    def build_criterion(self):
        return NegativeLogLikelihood(self.device)

    def _run_epoch(self, loader: DataLoader, train: bool, grad_clip: Optional[float] = None) -> Dict[str, float]:
        assert loader is not None, "Dataloader ist None."
        self.model.train(mode=train)
        running: Dict[str, float] = {}
        n = 0

        gts = []
        preds = []
        times = []
        ids = []

        pbar = tqdm.tqdm(loader, desc="Train" if train else "Valid", leave=False, ncols=150)
        for batch in pbar:
            if train:
                self.optimizer.zero_grad(set_to_none=True)
                metrics, log_partial_hazard, time_to_event, event = self.train_step(batch)  # muss 'loss' enthalten
                loss = metrics["loss"]
                if isinstance(loss, torch.Tensor):
                    loss = loss.mean()
                loss.backward()
                if grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                self.optimizer.step()

                if self.save_images:
                    self.save_batch_images(batch['img'])
                    self.save_images = False

            else:
                with torch.no_grad():
                    metrics, log_partial_hazard, time_to_event, event = self.valid_step(batch)

            # metriken sammeln
            for k, v in metrics.items():
                val = float(v.detach().cpu().item() if isinstance(v, torch.Tensor) else v)
                running[k] = running.get(k, 0.0) + val
            n += 1

            temp_dict = {k: v / max(n, 1) for k, v in running.items()}

            pbar.set_postfix(temp_dict)

            id = batch['id'].cpu().tolist()
            ids.extend(id)
            gts.extend(event.cpu().tolist())
            preds.extend(log_partial_hazard.cpu().tolist())
            times.extend(time_to_event.cpu().tolist())

        # Mittelwerte
        metric_dict = {k: v / max(n, 1) for k, v in running.items()}

        # metric_dict['c_index'] = concordance_index(np.array(times),
        #                                            np.array([-pred for pred in preds]),
        #                                            np.array(gts))

        # check if nan in preds
        if any(np.isnan(preds)):
            print("NaN detected in predictions, skipping c_index calculation.")
            metric_dict['c_index'] = float('nan')
        else:

            if self.base_config.data.side == 'both':
                df = pd.DataFrame({
                    'id': ids,
                    'time': times,
                    'event': gts,
                    'pred': preds
                })

                print('DF before', len(df))

                df_group = df.groupby('id').agg({
                    'pred': 'mean',
                    'time': 'first',
                    'event': 'max'
                }).reset_index()

                print('DF after', len(df_group))

                metric_dict['c_index_10y'] = c_index_t(
                    np.array(df_group['pred']),
                    np.array(df_group['time']),
                    np.array(df_group['event']),
                    time_horizon=(3650 - self.min_time) / (self.max_time - self.min_time)
                )
            else:

                metric_dict['c_index_10y'] = c_index_t(np.array(preds),
                                                       np.array(times),
                                                       np.array(gts),
                                                       time_horizon=(3650 - self.min_time) / (
                                                               self.max_time - self.min_time))

        print(f"[Epoch {n}/{len(loader)}]", metric_dict)
        return metric_dict

    def _forward_and_loss(self, batch):
        img = batch['img'].float().to(self.device)  # [B, C, H, W]

        time, event = (batch['time'].to(self.device), batch['event'].to(self.device))
        time = (time - self.min_time) / (self.max_time - self.min_time)
        time = time.float()
        time_to_predict = (3650 - self.min_time) / (self.max_time - self.min_time)
        time_to_predict = np.array(([time_to_predict for _ in range(time.shape[0])]), dtype=np.float32)

        if self.use_batch_inputs:
            batch_cont = {k: v.to(self.device) for k, v in batch['continues'].items()}
            batch_cat = {k: v.to(self.device) for k, v in batch['categorical'].items()}
            out = self.model(img, batch_cont=batch_cont, batch_cat=batch_cat, time=time_to_predict)  # [B, 1]
            loss = self.model.forward_loss(img, batch_cont=batch_cont, batch_cat=batch_cat,
                                           time=time.cpu().numpy(), event=event)
        else:
            batch_combined = batch['combined'].float().to(self.device)
            out = self.model(img, batch_combined, time=time_to_predict)  # [B, 1]
            # loss = self.criterion(out, time, event)
            loss = self.model.forward_loss(img, batch_combined, time=time.cpu().numpy(), event=event)

        return loss, {}, out, time, event

    def train_step(self, batch):
        self.model.train()
        loss, metrics, log_partial_hazard, time_to_event, event = self._forward_and_loss(batch)
        return {'loss': loss, **metrics}, log_partial_hazard, time_to_event, event

    @torch.no_grad()
    def valid_step(self, batch):
        self.model.eval()
        loss, metrics, log_partial_hazard, time_to_event, event = self._forward_and_loss(batch)
        return {'loss': loss, **metrics}, log_partial_hazard, time_to_event, event

    def save_batch_images(self, batch):
        for batch_idx in range(min(60, batch.shape[0])):
            plt.imshow(batch[batch_idx, 0, :, :].cpu(), cmap='gray')
            plt.savefig(join(self.workdir, f"batch_{batch_idx}.png"))
