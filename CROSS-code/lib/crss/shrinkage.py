import numpy as np


def clip_eta(eta, low=0.0, high=1.0):
    return float(np.clip(eta, low, high))


def estimate_directional_closed_form(E, delta_E_oof, U_r_full, eps=1e-12):
    A = E @ U_r_full
    A_oof = delta_E_oof @ U_r_full
    etas = np.zeros(U_r_full.shape[1], dtype=np.float64)
    for j in range(U_r_full.shape[1]):
        num = float(np.sum(A[:, j] * A_oof[:, j]))
        den = float(np.sum(A_oof[:, j] ** 2)) + eps
        etas[j] = clip_eta(num / den)
    return etas


def apply_shrinkage(A_pred, U_r, etas, residual_std=None):
    if A_pred.ndim == 1:
        A_pred = A_pred.reshape(-1, 1)
    r = len(etas)
    delta = (A_pred[:, :r] * np.atleast_2d(etas[:r])) @ U_r[:, :r].T
    if residual_std is not None:
        delta = delta * residual_std[None, :]
    return delta
