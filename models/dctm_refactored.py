# dctm_refactored.py
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lifelines.utils import concordance_index
from scipy import optimize

# ──────────────────────────────────────────────────────────────────────────────
# Hilfstyp: Output eines einzigen Forward-Passes (alles float32/param-dtype)
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class DCTMPred:
    z: torch.Tensor    # h(t;x)                 [B], same dtype/device as params
    jac: torch.Tensor  # h'(t;x)                [B], clamped >= 1e-12
    risk: torch.Tensor # log cumulative hazard  [B]

# ──────────────────────────────────────────────────────────────────────────────
# Familie (wie Original, aber stabil geloggt)
# ──────────────────────────────────────────────────────────────────────────────
gompertz_extra_inter = float(np.log(-np.log(0.5)))
logistic_extra_inter = 0.0
extra_inter = {'logistic': logistic_extra_inter, 'gompertz': gompertz_extra_inter}

class get_family_function(object):
    def __init__(self, family: str):
        self.family = family
        self.familyfuns = {
            'logistic': {
                'logpdf': lambda x: torch.log(torch.clamp(torch.sigmoid(x), 1e-12)) +
                                    torch.log(torch.clamp(1 - torch.sigmoid(x), 1e-12)),
                'pdf':    lambda x: torch.sigmoid(x) * (1 - torch.sigmoid(x)),
                'cdf':    torch.sigmoid,
                'logsurv':lambda x: torch.log(torch.clamp(1 - torch.sigmoid(x), 1e-12)),
            },
            'gompertz': {
                'logpdf': lambda x: x - torch.exp(x),
                'pdf':    lambda x: torch.exp(x - torch.exp(x)),
                'cdf':    lambda x: 1 - torch.exp(-torch.exp(x)),
                'logsurv':lambda x: -torch.exp(x),
            }
        }
    def pdf(self, x):     return self.familyfuns[self.family]['pdf'](x)
    def cdf(self, x):     return self.familyfuns[self.family]['cdf'](x)
    def logpdf(self, x):  return self.familyfuns[self.family]['logpdf'](x)
    def logsurv(self, x): return self.familyfuns[self.family]['logsurv'](x)

# ──────────────────────────────────────────────────────────────────────────────
# Bernstein-Basis – gleiche Logik wie Original (NumPy), aber DTYPE/DEVICE-SAFE
# ──────────────────────────────────────────────────────────────────────────────
class bernstein_basis(object):
    def __init__(self, n):
        self.n = n
        self.funcs = []
        self.strings = []
        self.derivs = []
        from scipy.special import comb
        def create_base_fun(n, v):
            b = comb(n, v, exact=True)
            return lambda x: b * x**v * (1-x)**(n-v)
        def create_base_fun_string(n, v):
            b = comb(n, v, exact=True)
            return f'{b} * x**{v} * (1-x)**{n-v}'
        def create_base_der(n, v):
            from scipy.special import comb as c3
            b1 = c3(n-1, v-1, exact=True)
            b2 = c3(n-1, v, exact=True)
            return lambda x: n * ((b1 * x **(v-1) * (1-x)**(n-v)) - (b2 * x**v * (1-x)**(n-v-1)))
        for v in range(n+1):
            self.funcs.append(create_base_fun(n, v))
            self.strings.append(create_base_fun_string(n, v))
            self.derivs.append(create_base_der(n, v))
    def _run_float(self, t):
        out = np.empty(self.n+1)
        for v in range(self.n+1):
            out[v] = self.funcs[v](t)
        return torch.tensor(out)  # (n+1,) -> default float64, wird später .to(...) gecastet
    def _run_ndarray(self, t):
        out = np.empty((t.shape[0], self.n+1))
        for v in range(self.n+1):
            out[:,v] = self.funcs[v](t)
        return torch.tensor(out)  # (B, n+1)
    def run(self, t):
        if isinstance(t, (int, float)): return self._run_float(t).view(1,-1)
        elif isinstance(t, np.ndarray):
            if len(t.shape) > 2 or (len(t.shape) == 2 and t.shape[1] != 1):
                raise Exception('Ndarray should be 1D or have second dimension of size 1')
            return self._run_ndarray(t)
        else:
            raise Exception('Time should either be an int, a float or a np.ndarray')
    def _der_float(self, t):
        out = np.empty(self.n+1)
        for v in range(self.n+1):
            out[v] = self.derivs[v](t)
        return torch.tensor(out).view(1, -1)
    def _der_ndarray(self, t):
        out = np.empty((t.shape[0], self.n+1))
        for v in range(self.n+1):
            ans = self.derivs[v](t)
            if np.isnan(ans).sum() > 0:
                raise Exception('NANs when calculating derivative of bernstein basis')
            out[:,v] = ans
        return torch.tensor(out)
    def der(self, t):
        if isinstance(t, (int, float)): return self._der_float(t)
        elif isinstance(t, np.ndarray):
            t = np.clip(t, 1e-7, 1-1e-7)  # numerisch stabil
            if len(t.shape) > 2 or (len(t.shape) == 2 and t.shape[1] != 1):
                raise Exception('Ndarray should be 1D or have second dimension of size 1')
            return self._der_ndarray(t)
        else:
            raise Exception('Time should either be an int, a float or a np.ndarray')
    def _create_tte_fun(self, coeffs, intercept=0):
        full = []
        for v in range(self.n+1):
            full.append(f'({self.strings[v]} * {coeffs[v]})')
        full = ' + '.join(full)
        if intercept != 0.:
            full += f' - {intercept}'
        full = f'def f(x): return {full}'
        d = {}
        exec(full, d)
        return d['f']

# ──────────────────────────────────────────────────────────────────────────────
# Utils: DTYPE/DEVICE-SAFE Basis/Antibasis + risk
# ──────────────────────────────────────────────────────────────────────────────
def _np_like(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()

def _basis_on(model, time: torch.Tensor, which: str) -> torch.Tensor:
    # → bringt NumPy-Ergebnis sofort auf Param-Device/-Dtype (verhindert float64-Leck)
    device = next(model.parameters()).device
    dtype  = next(model.parameters()).dtype
    t_np   = _np_like(time)
    T = model.bernstein_basis.run(t_np) if which == "basis" else model.bernstein_basis.der(t_np)
    return T.to(device=device, dtype=dtype)

def _logcumhaz_from_z(z: torch.Tensor, family: get_family_function) -> torch.Tensor:
    Fz = family.cdf(z)
    S  = torch.clamp(1.0 - Fz, min=1e-12)
    H  = -torch.log(S)
    return torch.log(torch.clamp(H, min=1e-12))

# ──────────────────────────────────────────────────────────────────────────────
# Monotonie-Enforcer
# ──────────────────────────────────────────────────────────────────────────────
class bernstein_coefficients(nn.Module):
    def __init__(self): super().__init__()
    def forward(self, x):
        a = x[:, :1]
        b = F.softplus(x[:, 1:])
        c = torch.cat([a, b], dim=1)
        return torch.cumsum(c, dim=1)

# ──────────────────────────────────────────────────────────────────────────────
# Modelle (Loss entfernt). forward -> DCTMPred(z, jac, risk), alles im Param-Dtype
# ──────────────────────────────────────────────────────────────────────────────
class DCTM_general(nn.Module):
    def __init__(self, input_features, basis_features, family=''):
        super().__init__()
        self.linear = nn.Linear(input_features, basis_features)
        self.bernstein_basis = bernstein_basis(basis_features-1)
        self.coeffs = bernstein_coefficients()
        self.family = get_family_function(family)
        self.extra_inter = extra_inter[family]
    def forward(self, input: torch.Tensor, time: torch.Tensor) -> DCTMPred:
        coeffs = self.coeffs(self.linear(input))                 # (B,P+1) param-dtype
        basis  = _basis_on(self, time, "basis")                  # casted to param-dtype
        antib  = _basis_on(self, time, "antibasis")
        z   = torch.sum(coeffs * basis, dim=1)                   # (B,)
        jac = torch.sum(coeffs * antib, dim=1)                   # (B,)
        jac = torch.clamp(jac, min=1e-12)
        risk = _logcumhaz_from_z(z, self.family)
        return DCTMPred(z=z, jac=jac, risk=risk)
    # TTE wie Original
    def _find_tte_sample(self, coeffs):
        f = self.bernstein_basis._create_tte_fun(coeffs)
        if f(0.) * f(1.) > 0: return 0. if f(0.) > 0 else 1.
        sol = optimize.root_scalar(f, bracket=[0., 1.], method='bisect')
        return sol.root if sol.converged or sol.flag == '' else np.nan
    def _find_tte_batch(self, coeffs):
        ttes = np.empty(coeffs.shape[0])
        for i in range(coeffs.shape[0]): ttes[i] = self._find_tte_sample(coeffs[i])
        return ttes
    def tte(self, input):
        coeffs = self.coeffs(self.linear(input)).detach().cpu().numpy()
        return self._find_tte_batch(coeffs)

class DCTM_general_shift(nn.Module):
    def __init__(self, input_features, basis_features, family=''):
        super().__init__()
        self.w_input = nn.Linear(input_features, 1, bias=False)
        self.w_basis = nn.Parameter(torch.empty(1, basis_features))
        nn.init.uniform_(self.w_basis, -1.0, 1.0)
        self.bernstein_basis = bernstein_basis(basis_features-1)
        self.coeffs = bernstein_coefficients()
        self.family = get_family_function(family)
        self.extra_inter = extra_inter[family]
    def forward(self, input: torch.Tensor, time: torch.Tensor) -> DCTMPred:
        shift  = self.w_input(input).squeeze(1)                   # (B,)
        coeffs = self.coeffs(self.w_basis).expand(input.size(0), -1)
        basis  = _basis_on(self, time, "basis")
        antib  = _basis_on(self, time, "antibasis")
        z   = torch.sum(coeffs * basis, dim=1) + shift
        jac = torch.sum(coeffs * antib, dim=1)
        jac = torch.clamp(jac, min=1e-12)
        risk = _logcumhaz_from_z(z, self.family)
        return DCTMPred(z=z, jac=jac, risk=risk)
    # TTE analog Original
    def _find_tte_sample(self, coeffs, inter):
        f = self.bernstein_basis._create_tte_fun(coeffs, intercept=inter+self.extra_inter)
        if f(0.) * f(1.) > 0: return 0. if f(0.) > 0 else 1.
        sol = optimize.root_scalar(f, bracket=[0., 1.], method='bisect')
        return sol.root if sol.converged or sol.flag == '' else np.nan
    def _find_tte_batch(self, coeffs, inter):
        ttes = np.empty(coeffs.shape[0])
        for i in range(coeffs.shape[0]): ttes[i] = self._find_tte_sample(coeffs[i], inter[i].item())
        return ttes
    def tte(self, input):
        shift = self.w_input(input).squeeze(1).detach().cpu().numpy()
        coeffs = self.coeffs(self.w_basis).detach().cpu().repeat(len(shift),1).numpy()
        return self._find_tte_batch(coeffs, -shift)

class DCTM_general_shift_scale(nn.Module):
    def __init__(self, input_features, basis_features, family=''):
        super().__init__()
        self.wshift_input = nn.Linear(input_features, 1)
        self.wscale_input = nn.Linear(input_features, 1)
        self.w_basis = nn.Parameter(torch.empty(1, basis_features))
        nn.init.uniform_(self.w_basis, -1.0, 1.0)
        self.bernstein_basis = bernstein_basis(basis_features-1)
        self.coeffs = bernstein_coefficients()
        self.family = get_family_function(family)
        self.extra_inter = extra_inter[family]
    def forward(self, input: torch.Tensor, time: torch.Tensor) -> DCTMPred:
        shift = self.wshift_input(input).squeeze(1)
        scale = F.softplus(self.wscale_input(input)).squeeze(1)
        coeffs = self.coeffs(self.w_basis).expand(input.size(0), -1)
        basis  = _basis_on(self, time, "basis")
        antib  = _basis_on(self, time, "antibasis")
        z   = torch.sum(coeffs * basis, dim=1) * scale + shift
        jac = torch.sum(coeffs * antib, dim=1) * scale
        jac = torch.clamp(jac, min=1e-12)
        risk = _logcumhaz_from_z(z, self.family)
        return DCTMPred(z=z, jac=jac, risk=risk)
    def _find_tte_sample(self, coeffs, inter):
        f = self.bernstein_basis._create_tte_fun(coeffs, intercept=(inter+self.extra_inter))
        if f(0.) * f(1.) > 0: return 0. if f(0.) > 0 else 1.
        sol = optimize.root_scalar(f, bracket=[0., 1.], method='bisect')
        return sol.root if sol.converged or sol.flag == '' else np.nan
    def _find_tte_batch(self, coeffs, inter):
        ttes = np.empty(coeffs.shape[0])
        for i in range(coeffs.shape[0]): ttes[i] = self._find_tte_sample(coeffs[i], inter[i].item())
        return ttes
    def tte(self, input):
        shift = self.wshift_input(input).squeeze(1).detach().cpu().numpy()
        scale = F.softplus(self.wscale_input(input)).squeeze(1).detach().cpu().numpy()
        coeffs = self.coeffs(self.w_basis).detach().cpu().repeat(len(shift),1).numpy()
        return self._find_tte_batch(coeffs * scale.reshape(-1,1), -shift)

class DCTM_baseline(nn.Module):
    def __init__(self, basis_features, family=''):
        super().__init__()
        self.w_basis = nn.Parameter(torch.empty(1, basis_features))
        nn.init.uniform_(self.w_basis, -1.0, 1.0)
        self.bernstein_basis = bernstein_basis(basis_features-1)
        self.coeffs = bernstein_coefficients()
        self.family = get_family_function(family)
        self.extra_inter = extra_inter[family]
    def forward(self, time: torch.Tensor) -> DCTMPred:
        coeffs = self.coeffs(self.w_basis).expand(time.size(0), -1)
        basis  = _basis_on(self, time, "basis")
        antib  = _basis_on(self, time, "antibasis")
        z   = torch.sum(coeffs * basis, dim=1)
        jac = torch.sum(coeffs * antib, dim=1)
        jac = torch.clamp(jac, min=1e-12)
        risk = _logcumhaz_from_z(z, self.family)
        return DCTMPred(z=z, jac=jac, risk=risk)
    def _find_tte_sample(self, coeffs, inter=0):
        f = self.bernstein_basis._create_tte_fun(coeffs, intercept=inter+self.extra_inter)
        if f(0.) * f(1.) > 0: return 0. if f(0.) > 0 else 1.
        sol = optimize.root_scalar(f, bracket=[0., 1.], method='bisect')
        return sol.root if sol.converged or sol.flag == '' else np.nan
    def _find_tte_batch(self, coeffs):
        ttes = np.empty(coeffs.shape[0])
        for i in range(coeffs.shape[0]): ttes[i] = self._find_tte_sample(coeffs[i])
        return ttes
    def tte(self, batch_size):
        coeffs = self.coeffs(self.w_basis).detach().cpu().repeat(batch_size,1).numpy()
        return self._find_tte_batch(coeffs)

# ──────────────────────────────────────────────────────────────────────────────
# Factory (gleiche API wie vorher)
# ──────────────────────────────────────────────────────────────────────────────
def get_model_2(dctm, F=None, B=None, family=None):
    if dctm == 'baseline':               return DCTM_baseline(B, family=family)
    elif dctm == 'general_shift':        return DCTM_general_shift(F, B, family=family)
    elif dctm == 'general_shift_scale':  return DCTM_general_shift_scale(F, B, family=family)
    elif dctm == 'general':              return DCTM_general(F, B, family=family)
    else: raise Exception(f'Model {dctm} not implemented')

# ──────────────────────────────────────────────────────────────────────────────
# ENTKOPPELTER LOSS + C-Index (arbeiten direkt auf DCTMPred, kein Re-Forward)
# ──────────────────────────────────────────────────────────────────────────────
def dctm_nll(pred: DCTMPred, event: torch.Tensor, family: get_family_function, reduction: str = "mean") -> torch.Tensor:
    z, jac = pred.z, pred.jac
    e = event.reshape(-1).to(z.dtype).to(z.device)
    Fz = family.cdf(z)
    fz = family.pdf(z)
    nll = -( e * (torch.log(torch.clamp(fz, 1e-12)) + torch.log(torch.clamp(jac, 1e-12))) +
             (1 - e) * torch.log(torch.clamp(1 - Fz, 1e-12)) )
    return nll.mean() if reduction == "mean" else (nll.sum() if reduction == "sum" else nll)

def c_index_t_from_pred(pred: DCTMPred,
                        true_time: np.ndarray,
                        true_event: np.ndarray,
                        time_horizon: float) -> float:
    risk_np = pred.risk.detach().cpu().numpy()
    dummy_event = true_event.copy()
    dummy_event[true_time > time_horizon] = 0
    return float(concordance_index(true_time, -risk_np, event_observed=dummy_event))
