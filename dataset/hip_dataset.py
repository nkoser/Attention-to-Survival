from os.path import join
from typing import List, Dict, Any
import math
import monai
import numpy as np
import torch
import pandas as pd
from PIL import Image
from monai.data import CacheDataset
from torch.utils.data import Dataset
from config import Config
from dataset.custom_transform import BioMedCLIPProcessord, RandTextGeneratord, \
    TextGeneratord, \
    TableDataToVector, ImageProcessor
from utils import get_device


class HipDataset:

    def __init__(self, data: pd.DataFrame, config: Config = None):
        self.config = config
        data = data.dropna(subset=['Path'])
        # data = data[data['Side'] == 'left']
        self.data = data

        if isinstance(data, pd.DataFrame):
            self.data = self.__create_data_dict_from_df(data)

    def __create_data_dict_from_df(self, data) -> List[Dict[str, Any]]:
        data_list_dictionary = []
        for idx, row in data.iterrows():
            data_list_dictionary.append(
                {'image': join(self.config.data_dir, row['Path']),
                 'crfs': row.to_dict(),
                 'event': int(row['V1HIPI']),
                 'time': int(row['V1HIPF'])
                 }
                # 'text': generate_new_patient_text(row)}
            )
        return data_list_dictionary

    def __len__(self):
        return len(self.data)

    def create_train_set(self):
        return CacheDataset(self.data, self.train_transforms(), cache_rate=self.config.data.cache_rate)

    def create_val_set(self):
        return CacheDataset(self.data, self.val_transforms(), cache_rate=self.config.data.cache_rate)

    def train_transforms(self):
        return monai.transforms.Compose([
            BioMedCLIPProcessord(keys=['img'], config=self.config.data),
            RandTextGeneratord(keys=['text']),
            monai.transforms.RandGaussianNoised(keys=['img'],
                                                prob=self.config.data.noise.prob,
                                                mean=self.config.data.noise.mean,
                                                std=self.config.data.noise.std, ),
            monai.transforms.RandGaussianSmoothd(keys=['img'], prob=0.3),
            monai.transforms.RandAffined(keys=['img'],
                                         prob=self.config.data.affine.prob,
                                         rotate_range=(-math.radians(self.config.data.affine.rotate_range),
                                                       math.radians(self.config.data.affine.rotate_range)),
                                         translate_range=(
                                             -int(self.config.data.affine.translate * self.config.data.image_size),
                                             int(self.config.data.affine.translate * self.config.data.image_size)),
                                         padding_mode="zeros"),
            monai.transforms.RandZoomd(keys=['img'], min_zoom=self.config.data.zoom.min,
                                       max_zoom=self.config.data.zoom.max,
                                       prob=self.config.data.zoom.prob),
        ])

    def val_transforms(self):
        return monai.transforms.Compose([
            BioMedCLIPProcessord(keys=['img'], config=self.config.data),
            TextGeneratord(keys=['text']),
            # RandTextGeneratord(keys=['text']),
        ])


class HipDatasetBioMedClip(HipDataset):
    def __init__(self, data: pd.DataFrame, config: Config = None, device: str = 'cpu', statistics=None):
        self.statistics = statistics
        super().__init__(data, config, device)

    def train_transforms(self):
        return monai.transforms.Compose([
            BioMedCLIPProcessord(keys=['image'], config=self.config.data),
            TableDataToVector(keys=['text'], statistics_dict=self.statistics),
            monai.transforms.RandGaussianNoised(keys=['img'],
                                                prob=self.config.data.noise.prob,
                                                mean=self.config.data.noise.mean,
                                                std=self.config.data.noise.std, ),
            monai.transforms.RandGaussianSmoothd(keys=['img'], prob=0.3),
            monai.transforms.RandAffined(keys=['img'],
                                         prob=self.config.data.affine.prob,
                                         rotate_range=(-math.radians(self.config.data.affine.rotate_range),
                                                       math.radians(self.config.data.affine.rotate_range)),
                                         translate_range=(
                                             -int(self.config.data.affine.translate * self.config.data.image_size),
                                             int(self.config.data.affine.translate * self.config.data.image_size)),
                                         padding_mode="zeros"),
            monai.transforms.RandZoomd(keys=['img'], min_zoom=self.config.data.zoom.min,
                                       max_zoom=self.config.data.zoom.max,
                                       prob=self.config.data.zoom.prob),
        ])

    def val_transforms(self):
        return monai.transforms.Compose([
            BioMedCLIPProcessord(keys=['image'], config=self.config.data),
            TableDataToVector(keys=['text'], statistics_dict=self.statistics),
        ])


class HipDatasetBioMedClipDeepSurv(HipDatasetBioMedClip):
    def __init__(self, data: pd.DataFrame, config: Config = None, device: str = 'cpu', statistics=None):
        super().__init__(data, config, device, statistics)
        self.config = config
        data = data.dropna(subset=['Path'])
        # data = data[data['Side'] == 'left']
        self.data = data

        if isinstance(data, pd.DataFrame):
            self.data = self.__create_data_dict_from_df(data)

    def __create_data_dict_from_df(self, data) -> List[Dict[str, Any]]:
        data_list_dictionary = []
        for idx, row in data.iterrows():
            data_list_dictionary.append(
                {'img': join(self.config.data_dir, row['Path']),
                 'crfs': row.to_dict(),
                 'event': int(row['V1HIPI']),
                 'time': int(row['V1HIPF'])
                 }
            )
        return data_list_dictionary


class PairDataset(Dataset):

    def __init__(self, items):  # items: [{"image_path": str, "text": str}, ...]
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        x = self.items[i]
        return x


def make_collate_fn(processor):
    def collate_fn(batch):
        images = [Image.open(b["img"]).convert("RGB") for b in batch]
        texts = [b["text"] for b in batch]
        return processor(images=images, text=texts, padding=True, truncation=True, return_tensors="pt")

    return collate_fn


class FusionDataset:

    def __init__(self, data: pd.DataFrame, config: Config = None, drop_duplicates: bool = False):
        self.config = config
        data = data.dropna(subset=['Path'])
        if drop_duplicates:
            data = data.drop_duplicates(subset='ID', keep='first')

        self.device = get_device(self.config.device_nr)

        side = self.config.data.side
        drop_nan_columns = self.config.data.drop_nan_columns

        if side in ['left', 'right']:
            data = data[data['Side'] == side]

        if drop_nan_columns:
            for col in drop_nan_columns:
                if col in data.columns:
                    data[col] = pd.to_numeric(data[col], errors='coerce')
            data = data.dropna(subset=drop_nan_columns)

        self.data = data
        self.categorical = [k for k, v in self.config.data.categorical._to_dict().items()]
        self.continuous = self.config.data.continuous

        if isinstance(data, pd.DataFrame):
            self.data = self.__create_data_dict_from_df(data)

    def __create_data_dict_from_df(self, data) -> List[Dict[str, Any]]:
        data_list_dictionary = []
        for idx, row in data.iterrows():
            data_list_dictionary.append(
                {'image': join(self.config.data_dir, row['Path']),
                 'event': int(row['V1HIPI']),
                 'time': int(row['V1HIPF']),
                 'id': int(row['ID']),
                 'continues': {
                     col: np.float32(np.nan) if pd.isna(row[col]) else np.float32(row[col]) for col in self.continuous
                     # 'V1AGE': np.float32(np.nan) if pd.isna(row['V1AGE']) else np.float32(row['V1AGE']),
                     # 'V1WGHT': np.float32(np.nan) if pd.isna(row['V1WGHT']) else np.float32(row['V1WGHT']),
                     # 'V1HTCM25': np.float32(np.nan) if pd.isna(row['V1HTCM25']) else np.float32(row['V1HTCM25']),
                     # 'AGE': np.float32(np.nan) if pd.isna(row['AGE']) else np.float32(row['AGE']),
                     # 'BMI': np.float32(np.nan) if pd.isna(row['BMI']) else np.float32(row['BMI']),
                 },
                 'categorical': {

                     k: int(row[k]) for k in self.categorical
                     # 'V1DRINK': int(row['V1DRINK']),
                     # 'V1SMOKE': int(row['V1SMOKE']),
                     # 'V1HIP50_y': int(row['V1HIP50_y']),
                     # 'V1PFX': int(row['V1PFX'])
                     # 'DRINK3': int(row['DRINK3']),
                     # 'SMOKE': int(row['SMOKE']),
                     # 'STEVER': int(row['STEVER']),
                     # 'RA': int(row['RA']),
                     # 'PARENTHIP': int(row['PARENTHIP']),
                     # 'FRACTURE': int(row['FRACTURE']),
                 }
                 })

        return data_list_dictionary

    def __len__(self):
        return len(self.data)

    def create_train_set_text_only(self):
        return CacheDataset(self.data, cache_rate=self.config.data.cache_rate)

    def create_val_set_text_only(self):
        return CacheDataset(self.data, cache_rate=self.config.data.cache_rate)

    def create_train_set(self):
        return CacheDataset(self.data, self.train_transforms(), cache_rate=self.config.data.cache_rate, num_workers=8)

    def create_val_set(self):
        return CacheDataset(self.data, self.val_transforms(), cache_rate=self.config.data.cache_rate, num_workers=8)

    def train_transforms(self):

        processor = None
        if self.config.data.spatial_crop.use:
            processor = ImageProcessor(config=self.config)

        new_aug_pipeline = monai.transforms.Compose([
            BioMedCLIPProcessord(keys=['image'], config=self.config.data,
                                 processor=processor),
            monai.transforms.ToDeviceD(keys=['img'], device=self.device),
            monai.transforms.RandAffined(keys=['img'],
                                         prob=self.config.data.affine.prob,
                                         rotate_range=(-math.radians(self.config.data.affine.rotate_range),
                                                       math.radians(self.config.data.affine.rotate_range)),
                                         translate_range=(
                                             -int(self.config.data.affine.translate * self.config.data.image_size),
                                             int(self.config.data.affine.translate * self.config.data.image_size)),
                                         padding_mode="zeros",
                                         device=self.device),

            monai.transforms.RandZoomd(keys=['img'], min_zoom=self.config.data.zoom.min,
                                       max_zoom=self.config.data.zoom.max,
                                       # mode=("bilinear", "nearest"),
                                       prob=self.config.data.zoom.prob),

            monai.transforms.RandAdjustContrastd(keys=["img"], prob=self.config.data.adjust_contrast.prob,
                                                 gamma=self.config.data.adjust_contrast.gamma),

            monai.transforms.RandGaussianNoised(keys=['img'],
                                                prob=self.config.data.noise.prob,
                                                mean=self.config.data.noise.mean,
                                                std=self.config.data.noise.std, ),
            monai.transforms.RandGibbsNoiseD(keys=['img'], prob=self.config.data.gibbs_noise.prob, ),

            monai.transforms.RandGaussianSmoothd(keys=['img'],
                                                 prob=self.config.data.gaussian_smooth.prob,
                                                 sigma_x=self.config.data.gaussian_smooth.sigma_x,
                                                 sigma_y=self.config.data.gaussian_smooth.sigma_y

                                                 ),
            monai.transforms.RandCoarseDropoutd(keys=['img'],
                                                prob=self.config.data.dropout.prob,
                                                holes=self.config.data.dropout.holes,
                                                spatial_size=(self.config.data.dropout.size,
                                                              self.config.data.dropout.size))

        ])
        old_pipeline = monai.transforms.Compose([
            BioMedCLIPProcessord(keys=['image'], config=self.config.data,
                                 processor=processor),
            monai.transforms.ToDeviceD(keys=['img'], device=self.device),
            monai.transforms.RandGaussianNoised(keys=['img'],
                                                prob=self.config.data.noise.prob,
                                                mean=self.config.data.noise.mean,
                                                std=self.config.data.noise.std, ),
            # monai.transforms.ToDeviceD(keys=['img'], device=self.device),
            monai.transforms.RandGaussianSmoothd(keys=['img'],
                                                 prob=self.config.data.gaussian_smooth.prob,
                                                 ),
            monai.transforms.RandAffined(keys=['img'],
                                         prob=self.config.data.affine.prob,
                                         rotate_range=(-math.radians(self.config.data.affine.rotate_range),
                                                       math.radians(self.config.data.affine.rotate_range)),
                                         translate_range=(
                                             -int(self.config.data.affine.translate * self.config.data.image_size),
                                             int(self.config.data.affine.translate * self.config.data.image_size)),
                                         padding_mode="zeros",
                                         device=self.device),
            monai.transforms.RandZoomd(keys=['img'], min_zoom=self.config.data.zoom.min,
                                       max_zoom=self.config.data.zoom.max,
                                       prob=self.config.data.zoom.prob),
        ])

        return new_aug_pipeline if self.config.data.new_aug else old_pipeline

        # monai.transforms.Compose(
        #    [monai.transforms.RandSpatialCropD(keys=['img'], roi_size=(self.config.data.spatial_crop.size,
        #                                                               self.config.data.spatial_crop.size),
        #                                       random_size=False),
        #     monai.transforms.ResizeD(keys=['img'],
        #                              spatial_size=(self.config.data.image_size, self.config.data.image_size))
        #     ]) if self.config.data.spatial_crop.use else monai.transforms.Identityd(keys=['img'])

    def val_transforms(self):
        processor = None
        if self.config.data.spatial_crop.use:
            processor = ImageProcessor(config=self.config)

        return monai.transforms.Compose([
            BioMedCLIPProcessord(keys=['image'], config=self.config.data, processor=processor),
            # RandTextGeneratord(keys=['text']),
        ])


class DLBLDataset:
    def __init__(self, data: pd.DataFrame, config: Config = None):
        self.config = config
        data = data.dropna(subset=['Path'])

        self.device = get_device(self.config.device_nr)

        side = self.config.data.side
        drop_nan_columns = self.config.data.drop_nan_columns

        if side in ['left', 'right']:
            data = data[data['Side'] == side]

        if drop_nan_columns:
            for col in drop_nan_columns:
                if col in data.columns:
                    data[col] = pd.to_numeric(data[col], errors='coerce')
            data = data.dropna(subset=drop_nan_columns)

        self.data = data  # Filtered DataFrame
        self.categorical = [k for k, v in self.config.data.categorical._to_dict().items()]
        print("Categorical columns:", self.categorical)
        self.continuous = self.config.data.continuous

        # Für Testzwecke --> Normalisierung in Trainer Klasse
        # for col in self.continuous:
        #     if col in self.data.columns:
        #         col_min = self.data[col].min()
        #         col_max = self.data[col].max()
        #         if col_max - col_min > 0:
        #             self.data[col] = (self.data[col] - col_min) / (col_max - col_min)
        #         else:
        #             self.data[col] = 0.0  # If all values are the same, set to 0.0

        if isinstance(data, pd.DataFrame):
            self.data = self.__create_data_dict_from_df(data)

    def __create_data_dict_from_df(self, data) -> List[Dict[str, Any]]:
        data_list_dictionary = []
        for idx, row in data.iterrows():
            data_list_dictionary.append(
                {'image': join(self.config.data_dir, row['Path']),
                 'event': int(row['V1HIPI']),
                 'time': int(row['V1HIPF']),
                 'id': int(row['ID']),
                 'continues': {
                     col: np.float32(np.nan) if pd.isna(row[col]) else np.float32(row[col]) for col in self.continuous},
                 #  'categorical': {
                 #      k: int(row[k]) for k in self.categorical}
                 'categorical': {
                     k: (int(row[k]) if (k in row.index and not pd.isna(row[k])) else -1) for k in self.categorical},
                 'combined': torch.tensor([
                                              np.float32(np.nan) if pd.isna(row[col]) else np.float32(row[col]) for col
                                              in self.continuous
                                          ] + [
                                              float(int(row[k])) if (k in row.index and not pd.isna(row[k])) else -1.0
                                              for k in self.categorical
                                          ], dtype=torch.float32)
                 })

        return data_list_dictionary

    def __len__(self):
        return len(self.data)

    def create_train_set_text_only(self):

        return CacheDataset(self.data, cache_rate=self.config.data.cache_rate)

    def create_val_set_text_only(self):
        return CacheDataset(self.data, cache_rate=self.config.data.cache_rate)

    def create_train_set(self):
        return CacheDataset(self.data, self.train_transforms(), cache_rate=self.config.data.cache_rate, num_workers=8)

    def create_val_set(self):
        return CacheDataset(self.data, self.val_transforms(), cache_rate=self.config.data.cache_rate, num_workers=8)

    def train_transforms(self):

        processor = None
        if self.config.data.spatial_crop.use:
            processor = ImageProcessor(config=self.config)

        return monai.transforms.Compose([
            BioMedCLIPProcessord(keys=['image'], config=self.config.data,
                                 processor=processor),
            monai.transforms.ToDeviceD(keys=['img'], device=self.device),
            monai.transforms.RandGaussianNoised(keys=['img'],
                                                prob=self.config.data.noise.prob,
                                                mean=self.config.data.noise.mean,
                                                std=self.config.data.noise.std, ),
            monai.transforms.RandGaussianSmoothd(keys=['img'],
                                                 prob=self.config.data.gaussian_smooth.prob,
                                                 ),
            monai.transforms.RandAffined(keys=['img'],
                                         prob=self.config.data.affine.prob,
                                         rotate_range=(-math.radians(self.config.data.affine.rotate_range),
                                                       math.radians(self.config.data.affine.rotate_range)),
                                         translate_range=(
                                             -int(self.config.data.affine.translate * self.config.data.image_size),
                                             int(self.config.data.affine.translate * self.config.data.image_size)),
                                         padding_mode="zeros",
                                         device=self.device),
            monai.transforms.RandZoomd(keys=['img'], min_zoom=self.config.data.zoom.min,
                                       max_zoom=self.config.data.zoom.max,
                                       prob=self.config.data.zoom.prob),
        ])

    def val_transforms(self):
        processor = None
        if self.config.data.spatial_crop.use:
            processor = ImageProcessor(config=self.config)

        return monai.transforms.Compose([
            BioMedCLIPProcessord(keys=['image'], config=self.config.data, processor=processor),
            # RandTextGeneratord(keys=['text']),
        ])
