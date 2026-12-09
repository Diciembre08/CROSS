import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ..pls_svd_estimators import inv_sqrtm_psd


class CanonicalTeacher:
    def __init__(self, pca_dim=80, cca_components=3, cca_reg=0.01):
        self.pca_dim = pca_dim
        self.cca_components = cca_components
        self.cca_reg = cca_reg

    def fit(self, X_patient, Y_patient):
        N, D = X_patient.shape
        self.scaler_ = StandardScaler()
        Xs = self.scaler_.fit_transform(X_patient)

        pd = min(self.pca_dim, N - 5, D)
        self.pca_ = PCA(n_components=pd, svd_solver="full")
        Xp = self.pca_.fit_transform(Xs)

        self.ys_ = StandardScaler()
        Ys = self.ys_.fit_transform(Y_patient)

        Cxx = Xp.T @ Xp / N
        Cyy = Ys.T @ Ys / N
        Cxy = Xp.T @ Ys / N
        Wx = inv_sqrtm_psd(Cxx + self.cca_reg * np.eye(pd))
        Wy = inv_sqrtm_psd(Cyy + self.cca_reg * np.eye(Ys.shape[1]))
        U, S, _ = np.linalg.svd(Wx @ Cxy @ Wy, full_matrices=False)

        K = min(self.cca_components, len(S))
        self.W_x = Wx @ U[:, :K]
        self.canonical_corrs_ = S[:K]
        self.K_ = K
        inv_scale = 1.0 / (self.scaler_.scale_ + 1e-12)
        self.M_teacher_ = np.diag(inv_scale) @ self.pca_.components_.T @ self.W_x
        return self
