import numpy as np
from scipy.stats import pearsonr, spearmanr


def safe_corr(x, y, method="pearson"):
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3 or np.nanstd(x) == 0 or np.nanstd(y) == 0:
        return float("nan")
    if method == "pearson":
        return float(pearsonr(x, y)[0])
    return float(spearmanr(x, y).correlation)


def safe_mse(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    return float(np.mean((x[mask] - y[mask]) ** 2))


def inv_sqrtm_psd(M, eps=1e-12):
    ev, evec = np.linalg.eigh(M)
    ev = np.maximum(ev, eps)
    return evec @ np.diag(1.0 / np.sqrt(ev)) @ evec.T
