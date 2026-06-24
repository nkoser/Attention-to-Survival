import copy
import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch


def get_device(device_nr: int = 0) -> torch.device:
    """Return a CUDA device when available, otherwise CPU."""
    if torch.cuda.is_available():
        if device_nr >= torch.cuda.device_count():
            device_nr = 0
        device = torch.device(f"cuda:{device_nr}")
        print(f"Using device: {torch.cuda.get_device_name(device_nr)}")
        return device

    print("CUDA is not available. Using CPU.")
    return torch.device("cpu")


def set_global_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_train_val_ids(df: pd.DataFrame, seed=42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    np.random.seed(seed)
    patient_ids = df["ID"].unique()
    n_total = len(patient_ids)
    n_train = int(n_total * 0.75)
    n_val = int(n_total * 0.25)

    shuffled_ids = np.random.permutation(patient_ids)
    train_ids = shuffled_ids[:n_train]
    val_ids = shuffled_ids[n_train:n_train + n_val]

    train_df = df[df["ID"].isin(train_ids)]
    val_df = df[df["ID"].isin(val_ids)]
    return train_df, val_df


def to_device(batch: Any, device: torch.device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device)
    if isinstance(batch, (list, tuple)):
        return type(batch)(to_device(x, device) for x in batch)
    if isinstance(batch, dict):
        return {k: to_device(v, device) for k, v in batch.items()}
    return batch


def deep_update_dict(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = deep_update_dict(result[k], v)
        else:
            result[k] = v
    return result


def config_to_dict(cfg_obj) -> Dict[str, Any]:
    if hasattr(cfg_obj, "_to_dict"):
        return cfg_obj._to_dict()
    if isinstance(cfg_obj, dict):
        return {k: config_to_dict(v) for k, v in cfg_obj.items()}
    return copy.deepcopy(vars(cfg_obj))


def dict_to_config_like(config_class, data: Dict[str, Any]):
    return config_class(data)


def cast_columns(df: pd.DataFrame, continuous: List[str], categorical: List[str], impute=None) -> pd.DataFrame:
    for col in continuous:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in categorical:
        if col in df.columns:
            if impute is None:
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-1).astype(int)
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def preprocess_df(
    df: pd.DataFrame,
    continuous=None,
    categorical=None,
    impute: Optional[str] = None,
) -> pd.DataFrame:
    if categorical is None:
        categorical = ["V1DRINK", "V1SMOKE", "V1HIP50_y", "V1PFX"]
    if continuous is None:
        continuous = ["V1AGE", "V1WGHT", "V1HTCM25"]
    df = cast_columns(df, continuous, categorical, impute)

    if isinstance(impute, str):
        method = impute.lower()
        if method in ("mean", "median"):
            for col in continuous:
                if col in df.columns:
                    fill_value = df[col].mean() if method == "mean" else df[col].median()
                    if not pd.isna(fill_value):
                        df[col] = df[col].fillna(fill_value)
            for col in categorical:
                if col in df.columns:
                    df[col] = df[col].fillna(0)

    df = df[
        pd.to_numeric(df["V1HIPI"], errors="coerce").notnull()
        & pd.to_numeric(df["V1HIPF"], errors="coerce").notnull()
    ]
    return df
