from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .residual_subspace import (
    fit_residual_subspace,
    project_residuals,
    reconstruct_from_coordinates,
)


@dataclass
class CorrectionModelState:
    feature_scaler: StandardScaler
    coef: np.ndarray
    intercept: np.ndarray
    alpha: float
    rank: int
    feature_dim: int


def fit_residual_ridge(D, A, alpha=1.0):
    N, D_dim = D.shape
    _, r = A.shape
    scaler = StandardScaler()
    D_s = scaler.fit_transform(D)

    ridge = Ridge(alpha=alpha, fit_intercept=True, solver="svd")
    ridge.fit(D_s, A.ravel() if r == 1 else A)
    coef = np.atleast_2d(ridge.coef_).T
    intercept = np.atleast_1d(ridge.intercept_)
    if coef.shape[1] != r:
        coef = coef.reshape(D_dim, r)

    return CorrectionModelState(
        feature_scaler=scaler,
        coef=coef,
        intercept=intercept,
        alpha=alpha,
        rank=r,
        feature_dim=D_dim,
    )


def predict_residual_coordinates(D, state):
    A_hat = state.feature_scaler.transform(D) @ state.coef + state.intercept
    if A_hat.ndim == 1:
        A_hat = A_hat.reshape(-1, 1)
    return A_hat


def generate_correction_oof(E, D, patient_ids, subspace_state, alpha, n_inner=3,
                            center=True, scaling="raw", seed=42):
    N = len(patient_ids)
    delta_E_oof = np.zeros((N, 4), dtype=np.float64)

    unique_pids = sorted(set(patient_ids))
    rng = np.random.RandomState(seed)
    rng.shuffle(unique_pids)
    groups = np.array_split(unique_pids, n_inner)

    for heldout_pids in groups:
        heldout_set = set(heldout_pids)
        train_mask = np.array([pid not in heldout_set for pid in patient_ids])
        test_mask = ~train_mask
        if train_mask.sum() < 5 or test_mask.sum() < 1:
            continue

        ss = fit_residual_subspace(E[train_mask], rank=subspace_state.rank,
                                   center=center, scaling=scaling)
        model = fit_residual_ridge(D[train_mask], project_residuals(E[train_mask], ss), alpha)
        delta_E_oof[test_mask] = reconstruct_from_coordinates(
            predict_residual_coordinates(D[test_mask], model), ss)

    return delta_E_oof
