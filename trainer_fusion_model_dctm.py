from typing import Optional, Dict, Tuple

import numpy as np
import pandas as pd
import torch
import tqdm
from monai.data import DataLoader

from config import Config
from create_pseudo_report.create_clinical_encoding import normalize_time, compute_clinical_stats
from dataset.hip_dataset import FusionDataset, DLBLDataset
from models.FusionModel import ClinicalSpec, MultiModalFractureModel, TextEncoderDCTM
from models.VisionTimmMoswl import VisionTimmTransformer
from models.dctm import c_index_t
from models.easy_dctm_model import TextDCTM
from trainer_fusion_model import TrainerFusionModel
from utils import preprocess_df


class TrainerFusionModelDCTM(TrainerFusionModel):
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

        df = pd.read_csv(self.base_config.dataset_file)
        df = preprocess_df(df)
        self.min_time, self.max_time = normalize_time(df)

    def build_dataloaders(self) -> Tuple[DataLoader, Optional[DataLoader]]:
        continuous = self.base_config.data.continuous
        categorical = [k for k, _ in self.base_config.data.categorical._to_dict().items()]

        df = pd.read_csv(self.base_config.dataset_file)
        df = preprocess_df(df, continuous=continuous, categorical=categorical)

        train_df = df[df['use'] == 'train']
        val_df = df[df['use'] == 'val']

        stats = compute_clinical_stats(train_df)

        for col in continuous:
            # mu 26.5, std 4.6
            mu, sd = stats[col]
            train_df[col] = (train_df[col] - mu) / sd
            val_df[col] = (val_df[col] - mu) / sd

        if self.base_config.trainer.text_dctm:
            train_dataset = DLBLDataset(train_df, config=self.base_config, )
            val_dataset = DLBLDataset(val_df, config=self.base_config, )
        else:

            train_dataset = FusionDataset(train_df, config=self.base_config,
                                          drop_duplicates=self.base_config.data.drop_duplicates)
            val_dataset = FusionDataset(val_df, config=self.base_config,
                                        drop_duplicates=self.base_config.data.drop_duplicates)

        if self.base_config.trainer.text_only or self.base_config.trainer.text_dctm:
            train_loader = train_dataset.create_train_set_text_only()
            val_loader = val_dataset.create_val_set_text_only()
        else:
            train_loader = train_dataset.create_train_set()
            val_loader = val_dataset.create_val_set()

        train_loader = DataLoader(train_loader, batch_size=self.base_config.trainer.batch_size, shuffle=True,
                                  drop_last=True)
        val_loader = DataLoader(val_loader, batch_size=312, shuffle=False, drop_last=False)

        return train_loader, val_loader

    def build_model(self) -> Optional[torch.nn.Module]:

        clinical_spect = ClinicalSpec(
            continuous=self.base_config.data.continuous,
            categorical=self.base_config.data.categorical._to_dict(),
            d_model=self.base_config.model.clinical_spect.d_model,
            d_value=self.base_config.model.clinical_spect.d_value,
            d_name=self.base_config.model.clinical_spect.d_name,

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
        elif self.base_config.trainer.text_dctm:
            model = TextDCTM(dctm_config=self.base_config.model.dctm._to_dict())
        else:
            raise ValueError("Please specify one of image_only, text_only, or fusion mode.")

        return model.to(self.device)

    def build_criterion(self):
        return

    def _forward_and_loss(self, batch):

        if self.base_config.trainer.text_only or self.base_config.trainer.text_dctm:
            img = torch.randn(1, 3, 224, 224)  # dummy image for text only mode
        else:
            img = batch['img'].float().to(self.device)  # [B, C, H, W]

        batch_cont = batch['continues']  # [B, 3]

        batch_cont = {k: v.to(self.device) for k, v in batch_cont.items()}
        batch_cat = {k: v.to(self.device) for k, v in batch['categorical'].items()}

        time, event = (batch['time'].to(self.device), batch['event'].to(self.device))

        time = (time - self.min_time) / (self.max_time - self.min_time)
        time = time.float()

        time_to_predict = (self.base_config.trainer.time_horizon - self.min_time) / (self.max_time - self.min_time)
        time_to_predict = np.array(([time_to_predict for _ in range(time.shape[0])]), dtype=np.float32)

        if self.base_config.trainer.image_only:
            out = self.model(img, time=time_to_predict)  # [B, 1]
            loss = self.model.forward_loss(img, time.cpu().numpy(), event)
        elif self.base_config.trainer.text_only:
            out = self.model(batch_cont, batch_cat, time=time_to_predict)  # [B, 1]
            loss = self.model.forward_loss(batch_cont, batch_cat, time.cpu().numpy(), event)
        elif self.base_config.trainer.text_dctm:
            batch_combined = batch['combined'].float().to(self.device)
            out = self.model(batch_combined, time=time_to_predict)
            loss = self.model.forward_loss(batch_combined, time.cpu().numpy(), event)
        else:
            out = self.model(img, batch_cont, batch_cat, time=time_to_predict)  # [B, 1]
            loss = self.model.forward_loss(img, batch_cont, batch_cat, time.cpu().numpy(), event)

        return loss, {}, out, time, event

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

                if not self.base_config.trainer.text_only and not self.base_config.trainer.text_dctm:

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

        # metric_dict['c_index'] = concordance_index(times, [-pred for pred in preds], gts)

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
                    'event': 'first'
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
