# CROSS architecture

The PVQD-S implementation follows the paper's GCR, CER, and CRSS stages.

## 1. Frozen acoustic representation

`extract_features.py` scans record directories, loads the available `text1.wav`–`text6.wav` files at 16 kHz, and calls `BEATsExtractor`. The compressed NPZ cache holds a list of frame matrices for each record. The encoder runs in evaluation mode with gradients disabled.

## 2. Canonical Evidence Routing (CER)

Within each outer training fold, `CanonicalTeacher` fits standardized patient embeddings and GRBAS ratings, reduces acoustic dimension with PCA, then estimates regularized canonical directions. `compute_all_evidence_vectorized` scores frames against those directions. `CanonicalEvidencePooler` combines the top evidence frames with each utterance mean and averages the normalized utterance vectors for a patient.

`cep_pool_with_crossfit()` in `cross_pipeline.py` assembles this stage from `lib/canonical_evidence/`.

## 3. Geometric Correlation Regression (GCR)

`fit_pca_cca()` standardizes the pooled representations and five ratings, uses PCA and regularized CCA to find rating-aligned coordinates, and fits a joint linear readout. `predict_pca_cca()` applies the fitted transforms and clips predictions to `[0, 3]`.

## 4. Correlated Residual Subspace Shrinkage (CRSS)

`run_crss_fold()` generates inner out-of-fold base predictions using patient groups. It models the correlated residuals of R, B, A, and S in a low-rank subspace, estimates a ridge correction, and derives a direction-wise shrinkage factor from further out-of-fold correction predictions. `apply_crss_to_test()` adds the corrected RBAS residual while keeping the G coordinate from the base prediction.

## 5. Evaluation boundary

`cross_pipeline.py` loops over the fold CSV's patient-disjoint train/test splits. Canonical routing, joint readout, and residual correction are fitted inside each outer training fold. It combines the outer test predictions and logs the final macro metrics.
