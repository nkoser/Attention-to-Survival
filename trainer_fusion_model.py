from os.path import join
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import tqdm
from lifelines.utils import concordance_index
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader

from config import Config
from create_pseudo_report.create_clinical_encoding import compute_clinical_stats
from dataset.hip_dataset import FusionDataset
from models.DeepSurv import NegativeLogLikelihood
from models.FusionModel import ClinicalSpec, MultiModalFractureModel
from trainer import AbstractTrainer
from utils import get_train_val_ids, cast_columns


class TrainerFusionModel(AbstractTrainer):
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

    def build_model(self) -> Optional[torch.nn.Module]:
        clinical_spect = ClinicalSpec(
            continuous=self.base_config.data.continuous,
            categorical=self.base_config.data.categorical._to_dict(),
            d_model=self.base_config.model.clinical_spect.d_model,
            d_value=self.base_config.model.clinical_spect.d_value,
            d_name=self.base_config.model.clinical_spect.d_name,
        )

        model = MultiModalFractureModel(
            clinical_spect,
            d_model=self.base_config.model.fusion.d_model,
            n_heads=self.base_config.model.fusion.n_heads,
            n_fusion=self.base_config.model.fusion.num_cross_attention_layers,
            vision_name="vit_base_patch16_224",
            n_vis=self.base_config.model.fusion.n_vis,
            task="cox",
        )

        return model.to(self.device)

    # clinical_spect = ClinicalSpec(
    #    continuous=['AGE', 'BMI'],
    #    categorical={'DRINK3': 2, 'SMOKE': 3, 'STEVER': 2, 'RA': 2, 'PARENTHIP': 2, 'FRACTURE': 2, }
    # )
    #
    # model = MultiModalFractureModel(clinical_spect, d_model=512, n_heads=8, n_fusion=3,
    #                                vision_name="vit_base_patch16_224", n_vis=48, task="cox")
    #
    # return model.to(self.device)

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
        df = pd.read_csv(self.base_config.dataset_file)
        df = self.preprocess_df(df)

        train_df, val_df = get_train_val_ids(df)

        # df['use'] = 'train'
        # df.loc[df['ID'].isin(val_df['ID']), 'use'] = 'val'
        # df.to_csv('dataset_dataframe_train_val.csv', index=False)

        stats = compute_clinical_stats(train_df)

        for col in continuous:
            mu, sd = stats[col]
            train_df[col] = (train_df[col] - mu) / sd
            val_df[col] = (val_df[col] - mu) / sd

        train_dataset = FusionDataset(train_df, config=self.base_config)
        val_dataset = FusionDataset(val_df, config=self.base_config)

        train_loader = train_dataset.create_train_set()
        val_loader = val_dataset.create_val_set()

        train_loader = DataLoader(train_loader, batch_size=self.base_config.trainer.batch_size, shuffle=True,
                                  drop_last=True, num_workers=4)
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

            gts.extend(event.cpu().tolist())
            preds.extend(log_partial_hazard.cpu().tolist())
            times.extend(time_to_event.cpu().tolist())

        # Mittelwerte
        metric_dict = {k: v / max(n, 1) for k, v in running.items()}

        metric_dict['c_index'] = concordance_index(np.array(times),
                                                   np.array([-pred for pred in preds]),
                                                   np.array(gts))

        print(f"[Epoch {n}/{len(loader)}]", metric_dict)
        return metric_dict

    def _forward_and_loss(self, batch):
        img = batch['img'].to(self.device)  # [B, C, H, W]
        batch_cont = batch['continues']  # [B, 3]

        batch_cont = {k: v.to(self.device) for k, v in batch_cont.items()}
        batch_cat = {k: v.to(self.device) for k, v in batch['categorical'].items()}

        time, event = (batch['time'].to(self.device), batch['event'].to(self.device))

        out = self.model(img, batch_cont, batch_cat)  # [B, 1]
        loss = self.criterion(out, time, event)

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
