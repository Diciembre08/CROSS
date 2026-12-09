# CROSS

### From Voice Foundation Model Representations to Reliable Voice Quality Assessment via Joint Perceptual Geometry

CROSS jointly estimates the five GRBAS voice quality dimensions—**Grade, Roughness, Breathiness, Asthenia, and Strain**—from frozen audio representations. The pipeline combines **Geometric Correlation Regression (GCR)**, **Canonical Evidence Routing (CER)**, and **Correlated Residual Subspace Shrinkage (CRSS)** in a patient-disjoint evaluation workflow.

> **Paper:** *CROSS: From Voice Foundation Model Representations to Reliable Voice Quality Assessment via Joint Perceptual Geometry* (AAAI 2027).

## Method at a glance

```mermaid
flowchart LR
    A[Connected-speech audio<br/>text1.wav … text6.wav] --> B[Frozen BEATs encoder]
    B --> C[Frame-level representations]
    C --> D[CER<br/>canonical evidence + local/global pooling]
    D --> E[GCR<br/>PCA + regularized CCA + joint readout]
    E --> F[Five-dimensional GRBAS profile]
    F --> G[CRSS<br/>cross-fitted residual subspace]
    G --> H[Refined GRBAS prediction]
    Y[Training-fold GRBAS ratings] -. fit canonical geometry .-> D
    Y -. fit joint readout .-> E
    Y -. fit residual correction .-> G
```

| Stage | Role | Implementation |
| --- | --- | --- |
| Frozen representation | Extract frame features from 16 kHz audio with BEATs | `extract_features.py`, `beats/extractor.py` |
| CER | Score frame evidence against training-fold canonical directions, blend selected frames with the utterance mean, and aggregate utterances | `lib/canonical_evidence/`, `cep_pool_with_crossfit()` |
| GCR | Project pooled representations onto rating-aligned coordinates and jointly estimate GRBAS | `fit_pca_cca()`, `predict_pca_cca()` |
| CRSS | Learn a low-rank RBAS residual correction from inner cross-fitted predictions with direction-wise shrinkage | `lib/crss/` |
| Evaluation | Run five patient-disjoint folds and report PCC, SRCC, and MSE | `cross_pipeline.py` |

## Repository map

```text
.
├── cross_pipeline.py          # five-fold CROSS evaluation
├── extract_features.py        # frozen BEATs feature cache generation
├── lib/
│   ├── canonical_evidence/    # canonical teacher, frame evidence, pooling
│   ├── crss/                  # cross-fitting, residual subspace, shrinkage
│   ├── io_utils.py            # fold and GRBAS label readers
│   └── pls_svd_estimators.py  # numerical helpers and metrics
├── beats/                     # BEATs inference implementation
├── docs/
│   ├── architecture.md        # stage-by-stage implementation guide
│   └── data_format.md         # expected inputs and cache format
└── requirements.txt
```

## Setup

```bash
python -m pip install -r requirements.txt
```

Download the **BEATs_iter3+ (AS2M)** pretrained checkpoint from the [official Microsoft BEATs model table](https://github.com/microsoft/unilm/blob/master/beats/README.md#pre-trained-and-fine-tuned-tokenizers-and-models), or use its [official checkpoint download link](https://1drv.ms/u/s!AqeByhGUtINrgcpke6_lRSZEKD5j2Q?e=A3FpOf). Save it locally as `BEATs_iter3_plus_AS2M.pt` and pass that path to `--checkpoint`. The checkpoint is loaded only for frozen feature extraction.

## Prepare the data

The evaluation runner reads the following paths relative to the repository root:

```text
data/
├── embeddings/
│   └── layer12_text_frame_embeddings.npz
├── folds/
│   └── foldwise_projection_scores.csv
└── labels/
    ├── grbas_grade_only.xlsx
    ├── grbas_roughness_only.xlsx
    ├── grbas_breathiness_only.xlsx
    ├── grbas_asthenia_only.xlsx
    └── grbas_strain_only.xlsx
```

For feature extraction, organize each record in its own directory with `text1.wav` through `text6.wav` where available. The extractor matches record IDs against the label files, resamples audio to 16 kHz, and writes the compressed frame cache.

See [the data format guide](docs/data_format.md) for column names, array shapes, and record matching.

## Run the pipeline

If you already have the frame cache, start at step 2.

**1. Extract frozen features**

```bash
python extract_features.py \
  --audio-dir /path/to/pvqd-s/audio \
  --checkpoint /path/to/BEATs_iter3_plus_AS2M.pt \
  --labels-dir data/labels \
  --out data/embeddings/layer12_text_frame_embeddings.npz \
  --device cuda
```

Use `--device cpu` when running without CUDA.

**2. Evaluate CROSS**

```bash
python cross_pipeline.py
```

The runner logs the number of records and folds, the GCR baseline, and the final CROSS macro **PCC / SRCC / MSE**. The metrics are computed over patient-disjoint out-of-fold predictions; per-dimension PCC is also logged. Predictions are clipped to the GRBAS interval `[0, 3]`.

## Reference configuration

| Component | Setting | Value |
| --- | --- | ---: |
| CER | top-frame fraction | 0.10 |
| CER | local/global blend | 0.25 |
| GCR | PCA dimension | 80 |
| GCR | canonical components | 3 |
| GCR | CCA regularization | 0.01 |
| CRSS | residual rank | 3 |
| CRSS | ridge alpha | 1.0 |
| CRSS | inner base / correction folds | 3 / 3 |
| CRSS | shrinkage | out-of-fold, direction-wise closed form |

These values are set in `cross_pipeline.py` and `lib/crss/config.py`. The encoder is frozen; the downstream stages use closed-form fitting.

## Acknowledgment

The audio encoder follows the [official BEATs project](https://github.com/microsoft/unilm/tree/master/beats). Please consult the upstream project for its code and checkpoint terms.
