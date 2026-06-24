from typing import Hashable, Mapping

import monai
import numpy as np
import torch
from PIL import Image
from monai.config import KeysCollection
from monai.transforms import Compose, MapTransform, RandomizableTransform

from config import Config
from create_pseudo_report.create_clinical_encoding import encode_clinical_row


def generate_patient_text(row: dict) -> str:
    """Small placeholder used only by legacy text-only experiments."""
    age = row.get("AGE", row.get("V1AGE", "unknown"))
    bmi = row.get("BMI", "unknown")
    return f"Patient with age {age} and BMI {bmi}."


class TableDataToVector(MapTransform):
    def __init__(self, keys, statistics_dict):
        super().__init__(keys)
        self.statistics_dict = statistics_dict

    def __call__(self, data):
        d = dict(data)
        clinical_vec, clinical_dict = encode_clinical_row(d["crfs"], self.statistics_dict)
        d["clinic_vec"] = clinical_vec
        d["clinic_dict"] = clinical_dict
        d.pop("crfs", None)
        return d


class ApplyMedCLIPProcessord(MapTransform):
    """Legacy compatibility wrapper. It now only loads the image tensor."""

    def __init__(self, keys, text=None, processor=None, out_key="pixel_values"):
        super().__init__(keys)
        self.out_key = out_key

    def __call__(self, data):
        d = dict(data)
        for k in self.keys:
            img = d[k]
            if isinstance(img, str):
                img = Image.open(img).convert("RGB")
            d[self.out_key] = BioMedClipPreprocessor()(np.array(img))
        return d


class ApplyBioMedCLIPProcessord(MapTransform):
    """Legacy compatibility wrapper for image/text contrastive experiments."""

    def __init__(self, keys, tokenizer=None, processor=None, config: Config = None):
        super().__init__(keys)
        self.processor = processor if processor is not None else BioMedClipPreprocessor(config)

    def __call__(self, data):
        d = dict(data)
        image = d.get("img") or d.get("image")
        img = Image.open(image).convert("RGB") if isinstance(image, str) else image
        d["img"] = self.processor(np.array(img))
        d["text"] = d.get("text", "")
        return d


class BioMedCLIPProcessord(MapTransform):
    def __init__(self, keys, processor=None, config: Config = None):
        super().__init__(keys)
        self.processor = processor if processor is not None else BioMedClipPreprocessor(config)

    def __call__(self, data):
        d = dict(data)
        image = d["image"]
        img = Image.open(image).convert("RGB") if isinstance(image, str) else image
        d["img"] = self.processor(np.array(img))
        return d


class ImageProcessor:
    def __init__(self, config: Config = None):
        if config is None:
            raise ValueError("Config must be provided for ImageProcessor.")
        self.transforms = Compose([
            monai.transforms.ToTensor(),
            monai.transforms.EnsureChannelFirst(channel_dim=-1),
            monai.transforms.ScaleIntensity(minv=0.0, maxv=1.0),
            monai.transforms.NormalizeIntensity(
                subtrahend=tuple(config.data.mean),
                divisor=tuple(config.data.std),
                channel_wise=True,
            ),
            monai.transforms.RandSpatialCrop(
                roi_size=(config.data.spatial_crop.size, config.data.spatial_crop.size),
                random_size=False,
            ) if config.data.spatial_crop.use else monai.transforms.Resize(
                spatial_size=(config.data.image_size, config.data.image_size),
                anti_aliasing=True,
                mode="bicubic",
            ),
        ])

    def __call__(self, img):
        return self.transforms(img)


class BioMedClipPreprocessor:
    def __init__(self, config: Config = None):
        image_size = 224 if config is None else config.image_size
        mean = [0.48145466, 0.4578275, 0.40821073] if config is None else config.mean
        std = [0.26862954, 0.26130258, 0.27577711] if config is None else config.std

        self.transforms = Compose([
            monai.transforms.ToTensor(),
            monai.transforms.EnsureChannelFirst(channel_dim=-1),
            monai.transforms.Resize(
                spatial_size=(image_size, image_size),
                anti_aliasing=True,
                mode="bicubic",
            ),
            monai.transforms.ScaleIntensity(minv=0.0, maxv=1.0),
            monai.transforms.NormalizeIntensity(
                subtrahend=tuple(mean),
                divisor=tuple(std),
                channel_wise=True,
            ),
        ])

    def __call__(self, img):
        return self.transforms(img)


class TextGeneratord(MapTransform):
    def __init__(self, keys, tokenizer=None):
        super().__init__(keys)

    def __call__(self, data):
        d = dict(data)
        d["text"] = generate_patient_text(d.get("crfs", {}))
        d.pop("crfs", None)
        return d


class RandTextGeneratord(RandomizableTransform, MapTransform):
    def __init__(
        self,
        keys: KeysCollection,
        tokenizer: str | None = None,
        prob: float = 1,
        allow_missing_keys: bool = False,
    ) -> None:
        MapTransform.__init__(self, keys, allow_missing_keys)
        RandomizableTransform.__init__(self, prob)

    def __call__(self, data: Mapping[Hashable, torch.Tensor], lazy: bool | None = None) -> dict[Hashable, torch.Tensor]:
        d = dict(data)
        d["text"] = generate_patient_text(d.get("crfs", {}))
        d.pop("crfs", None)
        return d


class MedClipRandTextGeneratord(RandTextGeneratord):
    pass


class MedClipProcessord(ApplyMedCLIPProcessord):
    pass


class LoadPilImaged(MapTransform):
    def __init__(self, keys):
        super().__init__(keys)

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            image = d[key]
            d[key] = Image.open(image)
        return d


def get_training_transforms():
    return Compose([
        monai.transforms.RandGaussianNoise(prob=0.5, mean=0.0, std=0.4),
    ])
