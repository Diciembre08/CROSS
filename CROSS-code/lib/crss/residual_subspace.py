from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ResidualSubspaceState:
    U_r: np.ndarray
    singular_values: np.ndarray
    explained_variance_ratio: np.ndarray
    rank: int
    center_residuals: bool
    residual_mean: Optional[np.ndarray]
    residual_std: Optional[np.ndarray]
    scaling_mode: str


def fit_residual_subspace(E, rank, center=True, scaling="raw"):
    N, D = E.shape
    E_work = E.astype(np.float64).copy()
    residual_mean = None
    residual_std = None

    if center:
        residual_mean = E_work.mean(axis=0, keepdims=True)
        E_work = E_work - residual_mean

    if scaling == "per_dimension_zscore":
        residual_std = np.maximum(E_work.std(axis=0, ddof=0), 1e-12)
        E_work = E_work / residual_std

    _, S_full, Vt_full = np.linalg.svd(E_work, full_matrices=False)
    r = min(rank, D)
    total_var = float(np.sum(S_full ** 2))

    return ResidualSubspaceState(
        U_r=Vt_full[:r, :].T,
        singular_values=S_full[:r],
        explained_variance_ratio=(S_full[:r] ** 2) / max(total_var, 1e-12),
        rank=r,
        center_residuals=center,
        residual_mean=residual_mean,
        residual_std=residual_std,
        scaling_mode=scaling,
    )


def project_residuals(E, state):
    E_work = E.astype(np.float64).copy()
    if state.center_residuals and state.residual_mean is not None:
        E_work = E_work - state.residual_mean
    if state.scaling_mode == "per_dimension_zscore" and state.residual_std is not None:
        E_work = E_work / state.residual_std
    return E_work @ state.U_r


def reconstruct_from_coordinates(A, state):
    if A.ndim == 1:
        A = A.reshape(-1, 1)
    delta = A @ state.U_r.T
    if state.scaling_mode == "per_dimension_zscore" and state.residual_std is not None:
        delta = delta * state.residual_std
    return delta
