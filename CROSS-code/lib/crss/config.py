from dataclasses import dataclass


@dataclass
class CRSSConfig:
    enabled: bool = True
    base_oof_folds: int = 3
    correction_oof_folds: int = 3
    rank: int = 3
    ridge_alpha: float = 1.0
    center_residuals: bool = True
    residual_scaling: str = "per_dimension_zscore"
    shrinkage_mode: str = "oof_directional_closed_form"


DEFAULT_CRSS_CONFIG = CRSSConfig()
