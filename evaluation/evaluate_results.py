#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
from os.path import join

import math
from typing import Dict, Iterable, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index

from config import Config
from create_pseudo_report.create_clinical_encoding import normalize_time
from models.dctm import c_index_t
from utils import preprocess_df

try:
    from tqdm import trange
except Exception:
    trange = range  # fallback ohne tqdm


# ---------------- ValueWithConfidenceInterval (wie bei dir) ----------------
class ValueWithConfidenceInterval:
    def __init__(self, name: str, value: float, lower_bound: float = math.nan, upper_bound: float = math.nan):
        self.name = name
        self.value = value
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.name = name

    def print_stats(self):
        print(self.human_readable())

    def human_readable(self, include_name: bool = True, fixed_length=True):
        if fixed_length:
            result = f"{self.value:,.3f} ({self.lower_bound:,.3f}--{self.upper_bound:,.3f})"
        else:
            result = f"{self.value:,.3g} ({self.lower_bound:,.3g} to {self.upper_bound:,.3g})"
        return f"{self.name}: {result}" if include_name else result

    @classmethod
    def from_individual_values(cls, name: str, values: List[float], aggregate_logarithms=False, agg=np.mean):
        if aggregate_logarithms:
            avg = float(np.exp(agg(np.log(values))))
        else:
            avg = float(agg(values))
        lower_bound = float(np.percentile(values, 2.5))
        upper_bound = float(np.percentile(values, 97.5))
        return cls(name, avg, lower_bound, upper_bound)


# ---------------- Utilities ----------------

def _check_binary(y: np.ndarray):
    vals = np.unique(y[~np.isnan(y)])
    if not np.array_equal(vals, np.array([0, 1])):
        raise ValueError(f"event_col muss binär (0/1) sein. Gefunden: {vals}")


def _maybe_invert(scores: np.ndarray, invert: bool) -> np.ndarray:
    return -scores if invert else scores


def load_time_normalizer(train_dataset_file: Optional[str], dctm_model: bool) -> Optional[Tuple[float, float]]:
    """
    Returns (min_time, max_time) used for DCTM normalization.
    For Cox models we keep None because times stay in original units.
    """
    if not dctm_model or not train_dataset_file:
        return None
    df_train = preprocess_df(pd.read_csv(train_dataset_file))
    min_time, max_time = normalize_time(df_train)
    return min_time, max_time


def to_model_time(value: float, time_normalizer: Optional[Tuple[float, float]]) -> float:
    if time_normalizer is None:
        return value
    min_time, max_time = time_normalizer
    return (value - min_time) / (max_time - min_time)


def resolve_time_horizon(time_horizon: Optional[float], dctm_model: bool,
                         time_normalizer: Optional[Tuple[float, float]]) -> Optional[float]:
    """Convert horizon given in days to model time space (normalized for DCTM)."""
    if time_horizon is None:
        return None
    return to_model_time(time_horizon, time_normalizer) if dctm_model else time_horizon


def censor_times_events(times: np.ndarray, events: np.ndarray, horizon: float) -> Tuple[np.ndarray, np.ndarray]:
    """Censor events that occur after the horizon (event=0, time clipped to horizon)."""
    times_adj = np.minimum(times, horizon)
    events_adj = events.copy()
    events_adj[times > horizon] = 0
    return times_adj, events_adj


def censor_dataframe(df: pd.DataFrame, time_col: str, event_col: str, horizon: float) -> pd.DataFrame:
    times = df[time_col].to_numpy()
    events = df[event_col].to_numpy()
    times_adj, events_adj = censor_times_events(times, events, horizon)
    out = df.copy()
    out[time_col] = times_adj
    out[event_col] = events_adj
    return out


def prepare_auc_frame(df: pd.DataFrame, time_col: str, event_col: str,
                      horizon: Optional[float]) -> pd.DataFrame:
    """
    For AUC at a fixed horizon:
      - censor positives that are beyond the horizon
      - drop patients who are censored before the horizon without an event (event=0 and time < horizon)
    """
    if horizon is None:
        return df
    censored = censor_dataframe(df, time_col=time_col, event_col=event_col, horizon=horizon)
    return censored[~((censored[event_col] == 0) & (censored[time_col] < horizon))]


def parse_ref_threshold(s: str) -> float:
    """
    Erlaubt:
      - "0.37"  → feste Schwelle = 0.37
      - "-2.5:affine(0.109,0.849)" → schwelle = -2.5*0.109 + 0.849 (DXA-T-Score Mapping)
    """
    s = str(s).strip()
    if ":affine(" in s:
        tscore, rest = s.split(":affine(")
        tscore = float(tscore)
        a, b = rest.rstrip(")").split(",")
        return tscore * float(a) + float(b)
    return float(s)


def youden_threshold(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float, float]:
    fpr, tpr, thr = roc_curve(y_true, y_score)
    j = tpr - fpr
    k = int(np.argmax(j))
    sens = float(tpr[k])
    spec = float(1 - fpr[k])
    return float(thr[k]), sens, spec


def threshold_at_specificity(y_true: np.ndarray, y_score: np.ndarray, target_spec: float) -> float:
    fpr, tpr, thr = roc_curve(y_true, y_score)
    spec = 1 - fpr
    return float(np.interp(target_spec, spec[::-1], thr[::-1]).item())


def confusion_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> Tuple[
    int, int, int, int, float, float]:
    y_pred_pos = y_score > threshold
    tn = int(((~y_pred_pos) & (y_true == 0)).sum())
    tp = int((y_pred_pos & (y_true == 1)).sum())
    fp = int((y_pred_pos & (y_true == 0)).sum())
    fn = int(((~y_pred_pos) & (y_true == 1)).sum())
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    return tn, tp, fp, fn, spec, sens


# ---------------- c-Index (lifelines) ----------------

def c_index_bootstrap(times: np.ndarray, events: np.ndarray, scores: np.ndarray,
                      n_boot: int, rng: np.random.Generator, time_horizon: float | None = None,
                      dctm_model: bool = False) -> List[float]:
    n = len(times)
    vals = []
    i = 0
    tries = 0

    while i < n_boot and tries < n_boot * 10:
        idx = rng.choice(n, n, replace=True)
        if time_horizon is not None:
            c = float(c_index_t(scores[idx], times[idx], events[idx], time_horizon))
        else:
            c = float(concordance_index(times[idx], -scores[idx], events[idx]))
        if np.isfinite(c):
            vals.append(c)
            i += 1
        else:
            tries += 1
    return vals


def auc_bootstrap(y_true: np.ndarray, y_score: np.ndarray, n_boot: int, rng: np.random.Generator) -> List[float]:
    n = len(y_true)
    print("Bootstrapping AUC...", n)
    vals = []
    i = 0
    tries = 0
    while i < n_boot and tries < n_boot * 10:
        idx = rng.choice(n, n, replace=True)
        yt = y_true[idx]
        if yt.min() == yt.max():
            tries += 1
            continue
        vals.append(float(roc_auc_score(yt, y_score[idx])))
        i += 1
    return vals


def brier_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Einfacher Brier-Score fÃ¼r binÃ¤re Labels.
    Erwartet Wahrscheinlichkeiten (Scores 0..1) nach Bedarf invertiert.
    """
    y_true = 1-y_true  # 1=Ereignis, 0=kein Ereignis
    return float(np.mean((y_true - y_score) ** 2))


def brier_bootstrap(y_true: np.ndarray, y_score: np.ndarray, n_boot: int, rng: np.random.Generator) -> List[float]:
    n = len(y_true)
    vals = []
    i = 0
    while i < n_boot:
        idx = rng.choice(n, n, replace=True)
        vals.append(brier_score(y_true[idx], y_score[idx]))
        i += 1
    return vals


def scaled_brier_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Brier Skill Score (calibrated/standardized Brier):
    1 - BS_model / BS_ref, wobei BS_ref die Basisrate (PrÃ¤valenz) als konstante Vorhersage nutzt.
    """
    bs = brier_score(y_true, y_score)
    p_base = float(np.mean(y_true))
    bs_ref = p_base * (1 - p_base)
    if bs_ref <= 0:
        return float("nan")
    return float(1.0 - bs / bs_ref)


def scaled_brier_bootstrap(y_true: np.ndarray, y_score: np.ndarray, n_boot: int, rng: np.random.Generator) -> List[float]:
    n = len(y_true)
    vals = []
    i = 0
    while i < n_boot:
        idx = rng.choice(n, n, replace=True)
        vals.append(scaled_brier_score(y_true[idx], y_score[idx]))
        i += 1
    return vals


# ---------------- IPCW-Brier (@Horizon) ----------------

def ipcw_weights_at_t0(times: np.ndarray, events: np.ndarray, t0: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    IPCW-Gewichte fÃ¼r Horizon t0 (T in Tagen, events: 1=Event, 0=Censor).
    Gibt (weights, y_bin) zurÃ¼ck, wobei y_bin=1 falls Event bis t0.
    """
    times = np.asarray(times, float)
    events = np.asarray(events, int)
    censoring = 1 - events

    km = KaplanMeierFitter()
    km.fit(times, event_observed=censoring)

    def G(t):
        g = float(km.survival_function_at_times([t]).iloc[0])
        return max(g, 1e-12)

    y = ((times <= t0) & (events == 1)).astype(int)
    w = np.zeros_like(times, dtype=float)

    mask_event = (times <= t0) & (events == 1)
    w[mask_event] = np.array([1.0 / G(t) for t in times[mask_event]])

    mask_eventfree = (times > t0)
    if mask_eventfree.any():
        g_t0 = G(t0)
        w[mask_eventfree] = 1.0 / g_t0

    return w, y


def ipcw_brier_at_t0(times: np.ndarray, events: np.ndarray, p_risk: np.ndarray, t0: float) -> float:
    w, y = ipcw_weights_at_t0(times, events, t0)
    p = np.clip(p_risk, 1e-8, 1 - 1e-8)
    return float(np.sum(w * (y - p) ** 2) / np.sum(w)) if np.sum(w) > 0 else float("nan")


def ipcw_brier_bootstrap(times: np.ndarray, events: np.ndarray, p_risk: np.ndarray,
                         t0: float, n_boot: int, rng: np.random.Generator) -> List[float]:
    n = len(times)
    vals = []
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        vals.append(ipcw_brier_at_t0(times[idx], events[idx], p_risk[idx], t0))
    return vals


def ipcw_brier_skill_at_t0(times: np.ndarray, events: np.ndarray, p_risk: np.ndarray, t0: float) -> float:
    w, y = ipcw_weights_at_t0(times, events, t0)
    p = np.clip(p_risk, 1e-8, 1 - 1e-8)
    bs = float(np.sum(w * (y - p) ** 2) / np.sum(w)) if np.sum(w) > 0 else float("nan")
    if not np.isfinite(bs):
        return float("nan")
    p_base = float(np.sum(w * y) / np.sum(w))
    bs_ref = p_base * (1 - p_base)
    return float(1.0 - bs / bs_ref) if bs_ref > 0 else float("nan")


def ipcw_brier_skill_bootstrap(times: np.ndarray, events: np.ndarray, p_risk: np.ndarray,
                               t0: float, n_boot: int, rng: np.random.Generator) -> List[float]:
    n = len(times)
    vals = []
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        vals.append(ipcw_brier_skill_at_t0(times[idx], events[idx], p_risk[idx], t0))
    return vals


# ---------------- DXA-Referenz wie im Original ----------------

def sensitivity_at_dxa_specificity(
        y_true: np.ndarray,
        y_ref: np.ndarray,
        y_score: np.ndarray,
        ref_threshold: float,
        n_boot: int,
        rng: np.random.Generator,
) -> Dict[str, ValueWithConfidenceInterval]:
    """
    Liefert VCI-Objekte mit genau den Keys wie dein Original:
      dxa_specificity, dxa_sensitivity, specificity_at_dxa, sensitivity_at_dxa,
      difference_to_dxa_spec, difference_to_dxa_sens, threshold_at_dxa_spec
    """
    results = []
    for _ in trange(n_boot, desc="Bootstrapping sensitivity_at_dxa_specificity"):
        idx = rng.choice(len(y_true), len(y_true), replace=True)
        yt = y_true[idx]
        yr = y_ref[idx]
        ys = y_score[idx]

        # DXA-Klassifikation bei fester ref_threshold (T-Score -> affine Mapping möglich)
        tn, tp, fp, fn, dxa_spec, dxa_sens = confusion_at_threshold(yt, yr, ref_threshold)

        # Schwelle auf Zielscore bei gleicher Spezifität
        fprs, tprs, thresholds = roc_curve(yt, ys)
        thr = float(np.interp(dxa_spec, (1 - fprs)[::-1], thresholds[::-1]).item())
        tn2 = int(((ys <= thr) & (yt == 0)).sum())
        tp2 = int(((ys > thr) & (yt == 1)).sum())
        fp2 = int(((ys > thr) & (yt == 0)).sum())
        fn2 = int(((ys <= thr) & (yt == 1)).sum())
        spec2 = tn2 / (tn2 + fp2) if (tn2 + fp2) > 0 else float("nan")
        sens2 = tp2 / (tp2 + fn2) if (tp2 + fn2) > 0 else float("nan")

        results.append((dxa_spec, dxa_sens, spec2, sens2, thr))

    dxa_spec_vci = ValueWithConfidenceInterval.from_individual_values("dxa_specificity", [r[0] for r in results])
    dxa_sens_vci = ValueWithConfidenceInterval.from_individual_values("dxa_sensitivity", [r[1] for r in results])
    spec_at_vci = ValueWithConfidenceInterval.from_individual_values("specificity_at_dxa", [r[2] for r in results])
    sens_at_vci = ValueWithConfidenceInterval.from_individual_values("sensitivity_at_dxa", [r[3] for r in results])
    diff_spec_vci = ValueWithConfidenceInterval.from_individual_values("difference_to_dxa_spec",
                                                                       [r[2] - r[0] for r in results])
    diff_sens_vci = ValueWithConfidenceInterval.from_individual_values("difference_to_dxa_sens",
                                                                       [r[3] - r[1] for r in results])
    thr_at_vci = ValueWithConfidenceInterval.from_individual_values("threshold_at_dxa_spec", [r[4] for r in results])

    return {
        "dxa_specificity": dxa_spec_vci,
        "dxa_sensitivity": dxa_sens_vci,
        "specificity_at_dxa": spec_at_vci,
        "sensitivity_at_dxa": sens_at_vci,
        "difference_to_dxa_spec": diff_spec_vci,
        "difference_to_dxa_sens": diff_sens_vci,
        "threshold_at_dxa_spec": thr_at_vci,
    }


# ---------------- Fixed follow-up exakt wie bei dir ----------------

def apply_fixed_followup(df: pd.DataFrame, time_col: str, event_col: str, years: float,
                         time_normalizer: Optional[Tuple[float, float]] = None) -> pd.DataFrame:
    cutoff = to_model_time(365 * years, time_normalizer)
    return censor_dataframe(df, time_col=time_col, event_col=event_col, horizon=cutoff)


# ---------------- Hauptauswertung ----------------

def run(
        csv_path: str,
        event_col: str,
        time_col: str,
        pred_cols: List[str],
        invert_cols: Iterable[str] = (),
        ref_col: Optional[str] = None,
        ref_threshold: Optional[str] = None,
        n_boot: int = 2000,
        seed: int = 42,
        out_path: str = ".",
        out_csv: str = "metrics_summary.csv",
        fixed_followup_years: Optional[float] = None,
        time_horizon: Optional[float] = None,
        test_dataset_file: str = '../test_dataset_cleaned.csv',
        train_dataset_file: str = '../dataset_dataframe_train_val_01.csv',
        dctm_model=False,
        compute_brier: bool = False,
        brier_col: Optional[str] = None,
        calibrate_brier: bool = False,
        calibration_csv: Optional[str] = None,
        brier_is_survival: bool = True,
):
    df = pd.read_csv(csv_path)

    time_normalizer = load_time_normalizer(train_dataset_file, dctm_model)
    resolved_time_horizon = resolve_time_horizon(time_horizon, dctm_model, time_normalizer)

    if ref_col:
        dfp = pd.read_csv(join('..', test_dataset_file))
        dfp = dfp.dropna(subset='Path')
        df = pd.merge(df, dfp[['ID', ref_col]], on='ID', how='left').drop_duplicates(subset=['ID'])
        df = df[pd.to_numeric(df[ref_col], errors='coerce').notnull()]

    needed = [event_col, time_col, *pred_cols]
    if compute_brier and brier_col:
        needed.append(brier_col)
    if ref_col:
        needed.append(ref_col)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Columns are missing in CSV: {missing}")

    os.makedirs(out_path, exist_ok=True)
    out_csv = join(out_path, out_csv)

    if fixed_followup_years is not None:
        df = apply_fixed_followup(df, time_col=time_col, event_col=event_col, years=fixed_followup_years,
                                  time_normalizer=time_normalizer)

    df = df.copy()
    df[event_col] = df[event_col].astype(int)
    _check_binary(df[event_col].to_numpy())
    df = df.dropna(subset=[event_col, time_col, *pred_cols] + ([ref_col] if ref_col else []))

    y_event = df[event_col].to_numpy().astype(int)
    y_time = df[time_col].to_numpy().astype(float)
    y_time_for_diff, y_event_for_diff = y_time, y_event

    invert_set = set(invert_cols or [])
    rng = np.random.default_rng(seed)

    auc_df = prepare_auc_frame(df, time_col=time_col, event_col=event_col, horizon=resolved_time_horizon)

    # Referenz vorbereiten (DXA-Spalte)
    y_ref = None
    ref_thr_val = None
    if ref_col:
        y_ref = df[ref_col].to_numpy().astype(float)
        invert_ref = (ref_col in invert_set) or ref_col.endswith("FND")
        y_ref = _maybe_invert(y_ref, invert_ref)
        ref_thr_val = youden_threshold(y_event, y_ref)[0] if ref_threshold is None else parse_ref_threshold(
            ref_threshold)

    rows = []
    brier_score_map = {}
    for c in pred_cols:

        scores_raw = df[c].to_numpy().astype(float)
        scores = _maybe_invert(scores_raw, (c in invert_set) or c.endswith("FND"))
        scores_auc_raw = auc_df[c].to_numpy().astype(float)
        scores_auc = _maybe_invert(scores_auc_raw, (c in invert_set) or c.endswith("FND"))

        # --- Bootstrap AUC (Ausgabe als VCI, value = Mittel der Boots) ---
        auc_vals = auc_bootstrap(auc_df[event_col].to_numpy().astype(int), scores_auc,
                                 n_boot=n_boot, rng=rng)
        auc_vci = ValueWithConfidenceInterval.from_individual_values("AUC", auc_vals)

        # --- Bootstrap c-Index via lifelines (Ausgabe als VCI) ---
        cix_vals = c_index_bootstrap(y_time, y_event, scores, n_boot=n_boot, rng=rng,
                                     time_horizon=resolved_time_horizon,
                                     dctm_model=dctm_model)
        cix_vci = ValueWithConfidenceInterval.from_individual_values("C_index", cix_vals)

        # --- Brier-Score (IPCW @ Horizon) ---
        brier_vci = None
        brier_scaled_vci = None
        if compute_brier and resolved_time_horizon is not None:
            brier_source_col = brier_col if brier_col is not None else c
            # Wahrscheinlichkeiten aus gesamtem Datensatz (nicht AUC-Frame)
            brier_scores_raw = df[brier_source_col].to_numpy().astype(float)
            if brier_is_survival:
                brier_scores_raw = 1.0 - brier_scores_raw  # von S(t0) zu Risiko(t0)
            brier_scores = _maybe_invert(brier_scores_raw,
                                         (brier_source_col in invert_set) or brier_source_col.endswith("FND"))

            # Optional: IPCW-Logit-Kalibrierung auf separatem Split
            if calibrate_brier:
                calib_path = calibration_csv or "../dataset_dataframe_train_val_stratified.csv"
                try:
                    cal_df = pd.read_csv(calib_path)
                    cal_df = cal_df.dropna(subset=[event_col, time_col, brier_source_col])
                    cal_df[event_col] = cal_df[event_col].astype(int)
                    cal_df = prepare_auc_frame(cal_df, time_col=time_col, event_col=event_col,
                                               horizon=resolved_time_horizon)
                    cal_times = cal_df[time_col].to_numpy().astype(float)
                    cal_events = cal_df[event_col].to_numpy().astype(int)
                    w_cal, y_bin_cal = ipcw_weights_at_t0(cal_times, cal_events, resolved_time_horizon)
                    # Ziel = Risiko bis t0 (Event=1), daher y_bin_cal
                    cal_scores_raw = cal_df[brier_source_col].to_numpy().astype(float)
                    if brier_is_survival:
                        cal_scores_raw = 1.0 - cal_scores_raw
                    cal_scores = _maybe_invert(cal_scores_raw,
                                               (brier_source_col in invert_set) or brier_source_col.endswith("FND"))
                    a_cal, b_cal = fit_logit_calibrator(cal_scores, y_bin_cal, w=w_cal)
                    brier_scores = apply_logit_calibrator(brier_scores, a_cal, b_cal)
                except Exception:
                    pass

            bs_ipcw_vals = ipcw_brier_bootstrap(y_time, y_event, brier_scores,
                                                t0=resolved_time_horizon, n_boot=n_boot, rng=rng)
            brier_vci = ValueWithConfidenceInterval.from_individual_values("Brier_ipcw", bs_ipcw_vals)

            bss_vals = ipcw_brier_skill_bootstrap(y_time, y_event, brier_scores,
                                                  t0=resolved_time_horizon, n_boot=n_boot, rng=rng)
            brier_scaled_vci = ValueWithConfidenceInterval.from_individual_values("Brier_scaled_ipcw", bss_vals)
            brier_score_map[c] = brier_scores
        # --- Sensitivität @ DXA-Spezifität (auch vollständig gebootstrappt) ---
        dxa_dict = {}
        if ref_col is not None:
            dxa_dict = sensitivity_at_dxa_specificity(
                y_true=y_event, y_ref=y_ref, y_score=scores,
                ref_threshold=ref_thr_val, n_boot=n_boot, rng=rng
            )

        rows.append({
            "model": c,
            "AUC_value": auc_vci.value, "AUC_low": auc_vci.lower_bound, "AUC_high": auc_vci.upper_bound,
            "C_index_value": cix_vci.value, "C_index_low": cix_vci.lower_bound, "C_index_high": cix_vci.upper_bound,
            **({"Brier_value": brier_vci.value,
                "Brier_low": brier_vci.lower_bound,
                "Brier_high": brier_vci.upper_bound} if brier_vci else {}),
            **({"Brier_scaled_value": brier_scaled_vci.value,
                "Brier_scaled_low": brier_scaled_vci.lower_bound,
                "Brier_scaled_high": brier_scaled_vci.upper_bound} if brier_scaled_vci else {}),
            # human_readable (praktisch für Reports)
            "AUC_hr": auc_vci.human_readable(include_name=False),
            "C_index_hr": cix_vci.human_readable(include_name=False),
            **({"Brier_hr": brier_vci.human_readable(include_name=False)} if brier_vci else {}),
            **({"Brier_scaled_hr": brier_scaled_vci.human_readable(include_name=False)} if brier_scaled_vci else {}),
            **({k + "_value": v.value for k, v in dxa_dict.items()} if dxa_dict else {}),
            **({k + "_low": v.lower_bound for k, v in dxa_dict.items()} if dxa_dict else {}),
            **({k + "_high": v.upper_bound for k, v in dxa_dict.items()} if dxa_dict else {}),
            **({k + "_hr": v.human_readable(include_name=False) for k, v in dxa_dict.items()} if dxa_dict else {}),
        })

    # --- zweiseitige Bootstrap-Tests der Differenzen (AUC & C-Index) vs. erstem Modell ---
    tests = []
    if len(pred_cols) >= 2:
        base = pred_cols[0]
        s_base = _maybe_invert(df[base].to_numpy().astype(float), (base in invert_set) or base.endswith("FND"))
        s_base_auc = _maybe_invert(auc_df[base].to_numpy().astype(float), (base in invert_set) or base.endswith("FND"))
        for c in pred_cols[1:]:
            s_cmp = _maybe_invert(df[c].to_numpy().astype(float), (c in invert_set) or c.endswith("FND"))
            s_cmp_auc = _maybe_invert(auc_df[c].to_numpy().astype(float), (c in invert_set) or c.endswith("FND"))

            # AUC-Diff Bootstraps
            auc_b1 = auc_bootstrap(auc_df[event_col].to_numpy().astype(int), s_base_auc, n_boot=n_boot, rng=rng)
            auc_b2 = auc_bootstrap(auc_df[event_col].to_numpy().astype(int), s_cmp_auc, n_boot=n_boot, rng=rng)
            diffs_auc = np.array(auc_b1) - np.array(auc_b2)
            diff_obs_auc = float(roc_auc_score(auc_df[event_col].to_numpy().astype(int), s_base_auc)
                                 - roc_auc_score(auc_df[event_col].to_numpy().astype(int), s_cmp_auc))
            p_auc = float((np.abs(diffs_auc) >= abs(diff_obs_auc)).mean()) if len(diffs_auc) else float("nan")

            # c-Index-Diff Bootstraps
            cix_b1 = c_index_bootstrap(y_time, y_event, s_base,
                                       n_boot=n_boot, rng=rng,
                                       time_horizon=resolved_time_horizon,
                                       dctm_model=dctm_model)
            cix_b2 = c_index_bootstrap(y_time, y_event, s_cmp,
                                       n_boot=n_boot,
                                       rng=rng,
                                       time_horizon=resolved_time_horizon,
                                       dctm_model=dctm_model)
            diffs_cix = np.array(cix_b1) - np.array(cix_b2)
            if resolved_time_horizon is not None:
                diff_obs_cix = float(c_index_t(s_base, y_time, y_event, resolved_time_horizon)
                                     - c_index_t(s_cmp, y_time, y_event, resolved_time_horizon))
            else:
                diff_obs_cix = float(concordance_index(y_time, s_base, y_event)
                                     - concordance_index(y_time, s_cmp, y_event))
            p_cix = float((np.abs(diffs_cix) >= abs(diff_obs_cix)).mean()) if len(diffs_cix) else float("nan")

            entry = {"compare": f"{c} vs {base}",
                     "p_boot_auc_diff": p_auc,
                     "p_boot_cindex_diff": p_cix}

            if compute_brier:
                base_brier_col = brier_col if brier_col is not None else base
                cmp_brier_col = brier_col if brier_col is not None else c
                base_brier_scores = _maybe_invert(auc_df[base_brier_col].to_numpy().astype(float),
                                                  (base_brier_col in invert_set) or base_brier_col.endswith("FND"))
                cmp_brier_scores = _maybe_invert(auc_df[cmp_brier_col].to_numpy().astype(float),
                                                 (cmp_brier_col in invert_set) or cmp_brier_col.endswith("FND"))

                brier_b1 = brier_bootstrap(auc_df[event_col].to_numpy().astype(int), base_brier_scores,
                                           n_boot=n_boot, rng=rng)
                brier_b2 = brier_bootstrap(auc_df[event_col].to_numpy().astype(int), cmp_brier_scores,
                                           n_boot=n_boot, rng=rng)
                diffs_brier = np.array(brier_b1) - np.array(brier_b2)
                diff_obs_brier = float(brier_score(auc_df[event_col].to_numpy().astype(int), base_brier_scores)
                                       - brier_score(auc_df[event_col].to_numpy().astype(int), cmp_brier_scores))
                p_brier = float((np.abs(diffs_brier) >= abs(diff_obs_brier)).mean()) if len(diffs_brier) else float("nan")
                entry["p_boot_brier_diff"] = p_brier

            tests.append(entry)

    # Speichern & knappe Ausgabe
    result = pd.DataFrame(rows)
    result.to_csv(out_csv, index=False)

    print("\n=== Zusammenfassung (human-readable) ===")
    cols = ["model", "AUC_hr", "C_index_hr"] + (["Brier_hr", "Brier_scaled_hr"] if compute_brier else [])
    if ref_col:
        cols += ["dxa_specificity_hr", "dxa_sensitivity_hr", "specificity_at_dxa_hr", "sensitivity_at_dxa_hr",
                 "difference_to_dxa_spec_hr", "difference_to_dxa_sens_hr", "threshold_at_dxa_spec_hr"]
    print(result[cols].to_string(index=False))

    if tests:
        print("\n=== Bootstrap-Tests (zweiseitig) vs. Baseline (erstes Modell) ===")
        for t in tests:
            if compute_brier:
                print(
                    f"{t['compare']}: p(AUC-Diff) = {t['p_boot_auc_diff']:.4f} | "
                    f"p(C-index-Diff) = {t['p_boot_cindex_diff']:.4f} | "
                    f"p(Brier-Diff) = {t.get('p_boot_brier_diff', float('nan')):.4f}")
            else:
                print(
                    f"{t['compare']}: p(AUC-Diff) = {t['p_boot_auc_diff']:.4f} | "
                    f"p(C-index-Diff) = {t['p_boot_cindex_diff']:.4f}")

        print(f"\n-> Ergebnisse gespeichert in: {out_csv}")


# ---------------- CLI ----------------

def main():
    ap = argparse.ArgumentParser(
        description="Bootstrap-Auswertung (AUC, c-Index via lifelines) mit ValueWithConfidenceInterval-Logik."
    )
    ap.add_argument("--csv", required=True, help="Pfad zur CSV")
    ap.add_argument("--event_col", required=True, help="Binaeres Event-Label (0/1), z. B. V2HIPI")
    ap.add_argument("--time_col", required=True, help="Zeit-zu-Ereignis (Tage), z. B. V2HIPF")
    ap.add_argument("--pred_cols", nargs="+", required=True, help="Score-Spalten (Data_columns)")
    ap.add_argument("--invert_cols", nargs="*", default=[],
                    help="Spalten, bei denen hoehere Werte 'gesuender' sind (werden negiert)")
    ap.add_argument("--ref_col", default=None, help="Spalte fuer Referenz-Spezifitaet (z. B. DXA)")
    ap.add_argument("--ref_threshold", default=None,
                    help="Zahl oder Mapping wie '-2.5:affine(0.109,0.849)'")
    ap.add_argument("--n_boot", type=int, default=2000, help="Anzahl Bootstrap-Resamples")
    ap.add_argument("--seed", type=int, default=42, help="Zufallssamen fuer Reproduzierbarkeit")
    ap.add_argument("--out_csv", default="metrics_summary.csv", help="Ziel-CSV")
    ap.add_argument("--fixed_followup_years", type=float, default=None,
                    help="Optional: fixed follow-up in Jahren (z. B. 10)")
    ap.add_argument("--time_horizon", type=float, default=None,
                    help="Zeit-Horizont in Tagen fuer AUC/C-Index.")
    ap.add_argument("--test_dataset_file", type=str, default="test_dataset_cleaned.csv",
                    help="Pfad zur Test-Dataset-CSV fuer Referenzwerte")
    ap.add_argument("--train_dataset_file", type=str, default="dataset_dataframe_train_val_01.csv",
                    help="Trainingsdaten fuer Zeit-Normalisierung (DCTM).")
    ap.add_argument("--dctm_model", dest="dctm_model", action="store_true",
                    help="Zeitspalte ist 0..1-normalisiert (DCTM).")
    ap.add_argument("--cox_model", dest="dctm_model", action="store_false",
                    help="Zeitspalte in Tagen (Cox).")
    ap.set_defaults(dctm_model=False)
    ap.add_argument("--out_path", type=str, default=".", help="Ausgabeverzeichnis")
    ap.add_argument("--compute_brier", action="store_true", default=False,
                    help="Brier-Score (mit Bootstrap) berechnen")
    ap.add_argument("--brier_col", type=str, default=None,
                    help="Optionale Spalte für den Brier-Score (falls anders als pred_cols)")
    ap.add_argument("--calibrate_brier", action="store_true", default=False,
                    help="IPCW-logistische Rekalibrierung der Brier-Spalte vor Bewertung")
    ap.add_argument("--calibration_csv", type=str, default=None,
                    help="Pfad zur Kalibrier-CSV (Default: ../dataset_dataframe_train_val_stratified.csv)")
    ap.add_argument("--brier_is_survival", action="store_true", default=True,
                    help="True falls Brier-Spalte eine Ueberlebenswahrscheinlichkeit S(t0) enthaelt (wird zu Risiko gewandelt)")
    args = ap.parse_args()

    run(
        csv_path=args.csv,
        event_col=args.event_col,
        time_col=args.time_col,
        pred_cols=args.pred_cols,
        invert_cols=args.invert_cols,
        ref_col=args.ref_col,
        ref_threshold=args.ref_threshold,
        n_boot=args.n_boot,
        seed=args.seed,
        out_csv=args.out_csv,
        out_path=args.out_path,
        fixed_followup_years=args.fixed_followup_years,
        time_horizon=args.time_horizon,
        test_dataset_file=args.test_dataset_file,
        train_dataset_file=args.train_dataset_file,
        dctm_model=args.dctm_model,
        compute_brier=args.compute_brier,
        brier_col=args.brier_col,
        calibrate_brier=args.calibrate_brier,
        calibration_csv=args.calibration_csv,
        brier_is_survival=args.brier_is_survival,
    )


def main_2():
    config = Config.from_yaml("test_config.yaml")

    run(
        csv_path=config.csv,
        event_col=config.event_col,
        time_col=config.time_col,
        pred_cols=config.pred_cols,
        invert_cols=config.invert_cols,
        ref_col=config.ref_col,
        ref_threshold=config.ref_threshold,
        n_boot=config.n_boot,
        seed=config.seed,
        out_csv=config.out_csv,
        out_path=config.out_path,
        fixed_followup_years=config.fixed_followup_years,
        time_horizon=config.time_horizon,
        test_dataset_file=config.test_dataset_file,
        train_dataset_file=getattr(config, "train_dataset_file", None),
        dctm_model=config.dctm_model,
        compute_brier=getattr(config, "compute_brier", False),
        brier_col=getattr(config, "brier_col", None),
        calibrate_brier=getattr(config, "calibrate_brier", False),
        calibration_csv=getattr(config, "calibration_csv", None),
        brier_is_survival=getattr(config, "brier_is_survival", True),
    )


if __name__ == "__main__":
    main_2()

