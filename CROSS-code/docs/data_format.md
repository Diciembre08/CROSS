# Input data format

All paths below are resolved from the repository root by `cross_pipeline.py`.

## Audio directories

`extract_features.py --audio-dir` expects one directory per record. Within a record directory, it looks for `text1.wav` through `text6.wav`. Missing sentence files are skipped. The directory name is normalized by removing a trailing `nss` or `enss` marker before matching the label `record_id`.

```text
audio_root/
└── record_id/
    ├── text1.wav
    ├── text2.wav
    └── ...
```

## Frame cache

`data/embeddings/layer12_text_frame_embeddings.npz` is a compressed NPZ keyed by record ID. Each entry contains utterance frame arrays of shape `[T, 768]`, where `T` depends on the audio duration. The extractor stores these arrays as float16; the evaluation runner converts valid arrays to float32.

## Fold table

`data/folds/foldwise_projection_scores.csv` requires `record_id`, `fold_id`, and `split` columns. `split` values are `train` or `test`. Each fold defines the records used for fitting and held-out evaluation.

## GRBAS ratings

Place five spreadsheets in `data/labels/`:

| Dimension | Filename |
| --- | --- |
| Grade | `grbas_grade_only.xlsx` |
| Roughness | `grbas_roughness_only.xlsx` |
| Breathiness | `grbas_breathiness_only.xlsx` |
| Asthenia | `grbas_asthenia_only.xlsx` |
| Strain | `grbas_strain_only.xlsx` |

In each workbook, the first column identifies the record and a column containing `average` provides the numeric target. The loader keeps records shared across all five sheets.

The evaluation reads the fold table, five rating workbooks, and frame cache from the paths above. To generate the cache, supply the audio directories and the official BEATs checkpoint to `extract_features.py`.
