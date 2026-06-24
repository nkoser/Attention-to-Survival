from typing import Dict, Tuple

import pandas as pd
import torch
import math


def safe_val(x, default=None):
    try:
        if x is None: return default
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)): return default
        return float(x)
    except Exception:
        return default


def compute_clinical_stats(df: pd.DataFrame) -> Dict[str, Tuple[float, float]]:
    """
    Berechnet Mittelwert und Standardabweichung für kontinuierliche klinische Variablen.
    Gibt ein Dict {colname: (mean, std)} zurück.
    NaN-Werte werden ignoriert.

    Beispiel:
    (61.3, 9.4)
    """
    numeric_cols = ["V1AGE", "V1WGHT", "V1HTCM25", 'AGE', 'BMI']
    stats = {}
    for col in numeric_cols:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        mu = float(series.mean(skipna=True))
        sd = float(series.std(skipna=True))
        stats[col] = (mu, sd)
    return stats


def normalize_time(df: pd.DataFrame) -> Tuple[float, float]:
    """
     Caluclate min and max for time columns
    """
    time_col = 'V1HIPF'
    series = pd.to_numeric(df[time_col], errors="coerce")
    min_time = float(series.min(skipna=True))
    max_time = float(series.max(skipna=True))
    return min_time, max_time


class EncodeClinicalVariables:
    def __init__(self, df: pd.DataFrame):
        self.stats = compute_clinical_stats(df)
        print("Computed clinical stats:", self.stats)

    def __call__(self, row):
        return encode_clinical_row(row, self.stats)


def encode_clinical_row(row: dict, statistics: dict):
    """
    Baut einen [d_in]-Vektor aus kontinuierlichen + kategorialen Merkmalen.
    -> Kontinuierliche: z-Score mit groben Konstanten (ersetze sie später durch Train-Set-Statistiken!)
    -> Kategoriale: one-hot
    """
    # --- rohe Werte holen ---
    age = safe_val(row.get('V1AGE'))
    weight = safe_val(row.get('V1WGHT'))
    height = safe_val(row.get('V1HTCM25'))
    drink = row.get('V1DRINK')  # 0/1/None
    smoke = row.get('V1SMOKE')  # 0/1/2/None
    hip50 = row.get('V1HIP50_y')  # 0/1/None

    # --- einfache Standardisierung (Bitte durch echte Train-Stats ersetzen!) ---
    # Grobe Mittel/Std als Defaults (nur Start): age~60±10, weight~75±15, height~170±10
    def z(x, mu, sd):
        if x is None: return 0.0
        return (x - mu) / sd

    z_age = z(age, statistics['V1AGE'][0], statistics['V1AGE'][1])
    z_weight = z(weight, statistics['V1WGHT'][0], statistics['V1WGHT'][1])
    z_height = z(height, statistics['V1HTCM25'][0], statistics['V1HTCM25'][1])

    # drink: {0=no,1=yes,unk} -> 3
    oh_drink = [0.0, 0.0, 0.0]
    if drink in (0, 1):
        oh_drink[int(drink)] = 1.0
    else:
        oh_drink[2] = 1.0

    # smoke: {0=never,1=past,2=current,unk} -> 4
    oh_smoke = [0.0, 0.0, 0.0, 0.0]
    if smoke in (0, 1, 2):
        oh_smoke[int(smoke)] = 1.0
    else:
        oh_smoke[3] = 1.0

    # hip<50: {0=no,1=yes,unk} -> 3
    oh_hip50 = [0.0, 0.0, 0.0]
    if hip50 in (0, 1):
        oh_hip50[int(hip50)] = 1.0
    else:
        oh_hip50[2] = 1.0

    vec = [z_age, z_weight, z_height] + oh_drink + oh_smoke + oh_hip50
    clin_vec = torch.tensor(vec, dtype=torch.float32)

    clin_raw = {
        'age': torch.tensor(0.0 if age is None else age, dtype=torch.float32),
        'weight': torch.tensor(0.0 if weight is None else weight, dtype=torch.float32),
        'height': torch.tensor(0.0 if height is None else height, dtype=torch.float32),
        'drink': torch.tensor(3 if drink not in (0, 1) else drink, dtype=torch.long),  # 0/1/2? -> hier 0/1 und 2=unk
        'smoke': torch.tensor(3 if smoke not in (0, 1, 2) else smoke, dtype=torch.long),
        'hip50': torch.tensor(2 if hip50 not in (0, 1) else hip50, dtype=torch.long),
    }
    return clin_vec, clin_raw
