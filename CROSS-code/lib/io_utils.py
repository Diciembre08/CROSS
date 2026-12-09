from pathlib import Path

import pandas as pd

DIMS = ["G", "R", "B", "A", "S"]

DIM_FILE_MAP = {
    "G": "grbas_grade_only.xlsx",
    "R": "grbas_roughness_only.xlsx",
    "B": "grbas_breathiness_only.xlsx",
    "A": "grbas_asthenia_only.xlsx",
    "S": "grbas_strain_only.xlsx",
}


def load_grbas_labels(labels_dir, dims=None):
    if dims is None:
        dims = DIMS
    labels_dir = Path(labels_dir)
    merged = None
    for dim in dims:
        df = pd.read_excel(labels_dir / DIM_FILE_MAP[dim])
        df.columns = [str(c).strip() for c in df.columns]
        avg_col = [c for c in df.columns if "average" in c.lower()][0]
        id_col = df.columns[0]
        recs = []
        for _, row in df.iterrows():
            if pd.isna(row[avg_col]):
                continue
            recs.append({
                "record_id": str(row[id_col]).strip(),
                f"{dim}_average": round(float(row[avg_col]), 3),
            })
        dim_df = pd.DataFrame(recs)
        merged = dim_df if merged is None else merged.merge(dim_df, on="record_id", how="inner")
    return merged


def load_fold_splits(folds_dir):
    df = pd.read_csv(Path(folds_dir) / "foldwise_projection_scores.csv")
    folds = {}
    for fid in sorted(df["fold_id"].dropna().unique()):
        train = sorted(df[(df["fold_id"] == fid) & (df["split"] == "train")]["record_id"].unique())
        test = sorted(df[(df["fold_id"] == fid) & (df["split"] == "test")]["record_id"].unique())
        folds[int(fid)] = {"train": train, "test": test}
    return folds
