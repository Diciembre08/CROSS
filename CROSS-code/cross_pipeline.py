import logging
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.canonical_evidence.evidence import compute_all_evidence_vectorized, l2_normalize
from lib.canonical_evidence.pooler import CanonicalEvidencePooler
from lib.canonical_evidence.teacher import CanonicalTeacher
from lib.crss.config import CRSSConfig
from lib.crss.crossfit import apply_crss_to_test, build_correction_features, run_crss_fold
from lib.io_utils import DIMS, load_fold_splits, load_grbas_labels
from lib.pls_svd_estimators import inv_sqrtm_psd, safe_corr, safe_mse

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger("CROSS")

CROSS_DIR = Path(__file__).resolve().parent
DATA_DIR = CROSS_DIR / "data"
EMBED_DIR = DATA_DIR / "embeddings"
FOLDS_DIR = DATA_DIR / "folds"
LABELS_DIR = DATA_DIR / "labels"

FRAME_CACHE = EMBED_DIR / "layer12_text_frame_embeddings.npz"

CEP_TOP_FRACTION = 0.10
CEP_BETA = 0.25
PCA_DIM = 80
CCA_K = 3
CCA_REG = 0.01
CLIP_LO, CLIP_HI = 0, 3

CRSS_CONFIG = CRSSConfig(
    enabled=True,
    base_oof_folds=3,
    correction_oof_folds=3,
    rank=3,
    ridge_alpha=1.0,
    center_residuals=True,
    residual_scaling="per_dimension_zscore",
    shrinkage_mode="oof_directional_closed_form",
)


def fit_pca_cca(Xtr, Ytr, K=CCA_K, pca_dim=PCA_DIM, cca_reg=CCA_REG):
    xs = StandardScaler().fit(Xtr)
    Xs = xs.transform(Xtr)
    ys = StandardScaler().fit(Ytr)
    Ys = ys.transform(Ytr)

    pd = min(pca_dim, len(Xtr) - 5, Xs.shape[1])
    pca = PCA(n_components=pd, svd_solver="full").fit(Xs)
    Xp = pca.transform(Xs)

    n = len(Xtr)
    Cxx = Xp.T @ Xp / n
    Cyy = Ys.T @ Ys / n
    Cxy = Xp.T @ Ys / n
    Wx = inv_sqrtm_psd(Cxx + cca_reg * np.eye(pd))
    Wy = inv_sqrtm_psd(Cyy + cca_reg * np.eye(Ys.shape[1]))

    U, S, _ = np.linalg.svd(Wx @ Cxy @ Wy, full_matrices=False)
    A_x = Wx @ U[:, :K]
    lr = LinearRegression().fit(Xp @ A_x, Ys)

    return {"xs": xs, "ys": ys, "pca": pca, "A_x": A_x, "ridge": lr}


def predict_pca_cca(fit, Xte):
    Xs = fit["xs"].transform(Xte)
    Xp = fit["pca"].transform(Xs)
    Yh = fit["ys"].inverse_transform(fit["ridge"].predict(Xp @ fit["A_x"]))
    return np.clip(Yh, CLIP_LO, CLIP_HI)


def cep_pool_with_crossfit(all_frames, Y_all, train_mask):
    N = len(all_frames)
    train_idx = np.where(train_mask)[0]

    X_train_mean = np.zeros((len(train_idx), 768), dtype=np.float32)
    for k, i in enumerate(train_idx):
        utt_l2 = np.array([l2_normalize(f.mean(axis=0)) for f in all_frames[i]])
        X_train_mean[k] = utt_l2.mean(axis=0)

    teacher = CanonicalTeacher(pca_dim=PCA_DIM, cca_components=CCA_K, cca_reg=CCA_REG)
    teacher.fit(X_train_mean, Y_all[train_mask])
    M = teacher.M_teacher_
    rho = teacher.canonical_corrs_[:teacher.K_]

    pooler = CanonicalEvidencePooler(top_fraction=CEP_TOP_FRACTION, beta=CEP_BETA)
    X_pooled = np.zeros((N, 768), dtype=np.float32)
    for i in range(N):
        evidence = compute_all_evidence_vectorized(all_frames[i], M, rho)
        X_pooled[i] = pooler.pool_patient(all_frames[i], evidence)
    return X_pooled


def load_frame_cache(path):
    frame_data = np.load(path, allow_pickle=True)
    all_frames, all_pids = [], []
    for key in frame_data.files:
        utts = frame_data[key]
        valid = [
            u.astype(np.float32) for u in utts
            if u is not None and isinstance(u, np.ndarray) and u.ndim == 2 and u.shape[0] >= 1
        ]
        if valid:
            all_frames.append(valid)
            all_pids.append(str(key))
    return all_frames, all_pids


def main():
    grbas_idx = load_grbas_labels(LABELS_DIR).set_index("record_id")
    folds = load_fold_splits(FOLDS_DIR)
    all_frames, all_pids = load_frame_cache(FRAME_CACHE)

    Y_all = np.array(
        [[float(grbas_idx.loc[p, f"{d}_average"]) for d in DIMS] for p in all_pids],
        dtype=np.float32,
    )

    logger.info("=" * 60)
    logger.info(f"Patients: {len(all_pids)} | Folds: {len(folds)}")
    logger.info(
        f"Config: pi={CEP_TOP_FRACTION}, beta={CEP_BETA}, PCA={PCA_DIM}, "
        f"K={CCA_K}, reg={CCA_REG}, rank={CRSS_CONFIG.rank}, alpha={CRSS_CONFIG.ridge_alpha}"
    )
    logger.info("=" * 60)

    pooled, base_pred, base_true = {}, {}, {}
    t0 = time.time()

    for fid, split in sorted(folds.items()):
        train_mask = np.array([p in set(split["train"]) for p in all_pids])
        test_mask = np.array([p in set(split["test"]) for p in all_pids])
        if train_mask.sum() < 5 or test_mask.sum() < 1:
            continue

        X_pooled = cep_pool_with_crossfit(all_frames, Y_all, train_mask)
        Xt, Yt = X_pooled[train_mask], Y_all[train_mask]
        Xe, Ye = X_pooled[test_mask], Y_all[test_mask]

        fit = fit_pca_cca(Xt, Yt)
        pooled[fid] = (X_pooled, train_mask, test_mask, fit, Xe, Ye)
        base_pred[fid] = predict_pca_cca(fit, Xe)
        base_true[fid] = Ye

    t_base = time.time() - t0

    pred = np.vstack([base_pred[f] for f in sorted(base_pred)])
    true = np.vstack([base_true[f] for f in sorted(base_true)])
    base_macro = np.mean([safe_corr(pred[:, j], true[:, j]) for j in range(5)])
    logger.info(f"CEP + PCA-CCA ({t_base:.1f}s): macro PCC = {base_macro:.4f}")
    logger.info("  per dim PCC: " + str({d: round(safe_corr(pred[:, j], true[:, j]), 4)
                                          for j, d in enumerate(DIMS)}))

    t1 = time.time()
    corrected = {}
    for fid in sorted(pooled):
        X_pooled, train_mask, test_mask, fit, Xe, Ye = pooled[fid]
        Xt, Yt = X_pooled[train_mask], Y_all[train_mask]
        tids = [all_pids[i] for i in np.where(train_mask)[0]]

        ss, ms, etas = run_crss_fold(
            Xt, Yt, tids, CRSS_CONFIG,
            fit_fn=fit_pca_cca, predict_fn=predict_pca_cca,
        )
        Yh_base = predict_pca_cca(fit, Xe)
        Yh = apply_crss_to_test(build_correction_features(Yh_base), ms, ss, etas, Yh_base)
        corrected[fid] = (Yh, Ye)

    pred_c = np.vstack([corrected[f][0] for f in sorted(corrected)])
    true_c = np.vstack([corrected[f][1] for f in sorted(corrected)])
    t_crss = time.time() - t1

    per_dim = {d: round(safe_corr(pred_c[:, j], true_c[:, j]), 4) for j, d in enumerate(DIMS)}
    macro_pcc = float(np.mean([safe_corr(pred_c[:, j], true_c[:, j]) for j in range(5)]))
    macro_srcc = float(np.mean([safe_corr(pred_c[:, j], true_c[:, j], "spearman") for j in range(5)]))
    macro_mse = float(np.mean([safe_mse(pred_c[:, j], true_c[:, j]) for j in range(5)]))

    logger.info(f"CROSS ({t_crss:.1f}s): macro PCC = {macro_pcc:.4f} | "
                f"SRCC = {macro_srcc:.4f} | MSE = {macro_mse:.4f}")
    logger.info(f"  per dim PCC: {per_dim}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

