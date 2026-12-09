import numpy as np

from .config import CRSSConfig
from .correction_model import (
    CorrectionModelState,
    fit_residual_ridge,
    generate_correction_oof,
    predict_residual_coordinates,
)
from .features import build_correction_features
from .residual_subspace import (
    ResidualSubspaceState,
    fit_residual_subspace,
    project_residuals,
)
from .shrinkage import apply_shrinkage, estimate_directional_closed_form

RBAS_IDX = [1, 2, 3, 4]


def generate_base_oof(X_patient, Y_patient, patient_ids, n_inner, fit_fn, predict_fn, seed=42):
    N = len(patient_ids)
    base_oof = np.zeros((N, 5), dtype=np.float64)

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
        fit = fit_fn(X_patient[train_mask], Y_patient[train_mask])
        base_oof[test_mask] = predict_fn(fit, X_patient[test_mask])

    return base_oof


def run_crss_fold(X_patient, Y_patient, patient_ids, config, fit_fn, predict_fn):
    base_oof = generate_base_oof(
        X_patient, Y_patient, patient_ids,
        n_inner=config.base_oof_folds, fit_fn=fit_fn, predict_fn=predict_fn,
    )

    E = Y_patient[:, RBAS_IDX] - base_oof[:, RBAS_IDX]
    D = build_correction_features(base_oof)

    subspace_state = fit_residual_subspace(
        E, rank=config.rank,
        center=config.center_residuals, scaling=config.residual_scaling,
    )

    delta_E_oof = generate_correction_oof(
        E, D, patient_ids, subspace_state,
        alpha=config.ridge_alpha, n_inner=config.correction_oof_folds,
        center=config.center_residuals, scaling=config.residual_scaling,
    )

    etas = estimate_directional_closed_form(E, delta_E_oof, subspace_state.U_r)

    model_state = fit_residual_ridge(
        D, project_residuals(E, subspace_state), alpha=config.ridge_alpha)

    return subspace_state, model_state, etas


def apply_crss_to_test(D_test, model_state, subspace_state, etas, Y_base_test):
    delta = apply_shrinkage(
        predict_residual_coordinates(D_test, model_state),
        subspace_state.U_r, etas, subspace_state.residual_std,
    )
    Y_corrected = Y_base_test.copy()
    Y_corrected[:, 1:] += delta
    return np.clip(Y_corrected, 0, 3)
