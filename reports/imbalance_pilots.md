# One-fold imbalance training pilots

These CPU runs check that the training paths work on development data and provide early descriptive numbers. They use **one previously reused validation fold**, not an independent cohort. The shared and source-balanced options were developed after inspecting prior pilots and data screens; this is an adaptive comparison and cannot justify selecting a model or claiming improvement. The original holdout was not reevaluated.

All four runs used the same v2 split, fold 0, seed 42, ImageNet EfficientNet-B0 weights, partial fine-tuning, learning rate 0.0001, batch size 16 and CPU execution. The validation fold contained 60 positive and 2,341 negative frames. The table reports AP after the first epoch for each run; the baseline continued training as part of the separate ongoing five-fold comparison.

| Training approach | Training frame draws in the epoch | Fold 0 AP after epoch 1 | Fold 0 Brier | Median score |
|---|---:|---:|---:|---:|
| Weighted loss, historical transform | 8,647 | 0.5158 | Not retained for epoch 1 | Not retained for epoch 1 |
| Balanced sampling and positive-only augmentation | 2,856 | 0.6032 | 0.0548 | 0.0957 |
| Balanced sampling and shared expanded-canvas augmentation | 2,856 | 0.5058 | 0.7026 | 0.9037 |
| Source-balanced sampling and shared expanded-canvas augmentation | 2,856 | 0.4986 | 0.6594 | 0.8724 |

The baseline uses more optimizer steps per epoch. The first contrast also changes loss, exact-negative deduplication, sampling and augmentation together. Positive-only and shared augmentation differ both in which labels receive the transform and in whether rotation expands the canvas. The two shared-transform pilots use different negative sampling policies. These differences, small positive counts, one fold, image correlations and unknown patient links prevent causal or generalization conclusions. Scores are uncalibrated; no new threshold has been selected.

For scale inspection only, applying the reference cutoff 0.5 to the saved shared-augmentation pilot's validation scores flags 57 of 60 positive frames and 2,114 of 2,341 negative frames. The source-balanced pilot flags 57 positive and 2,116 negative frames, while the positive-only pilot flags 43 positive and 125 negative frames. These are descriptive counts on an already reused development fold, not proposed operating points or estimates for new patients. The two shared-transform pilots' Brier scores are high and their median scores are near 1, highlighting a score-scale problem in these runs; Brier combines multiple properties and does not by itself isolate calibration. The baseline's epoch-1 predictions were overwritten when a later epoch became best, so its epoch-1 Brier and median are not available from the saved best-predictions file.

The positive-only, shared and source-balanced pilots are separate from the predeclared two-arm five-fold comparison, which must be reported only when complete. New multi-fold studies need their own consistent source fingerprints and must not mix the pilot checkpoints into their results. The [comparison protocol](../docs/imbalance_experiment.md) and [follow-up plan](../docs/imbalance_ablation_plan.md) describe safeguards and limitations.

The v2 manifest SHA-256 is `5dd806f19796402b87087e4d625c2962cc69fd8ae24ff09e4f223936d5a6c7c2`. SHA-256 values of the local epoch histories, respectively, are `4ceb03a924aede2cb88f2d0292d3a9f6c2a067274130d7f00a8b5f7f4e41dcd5`, `bd687fcb7ef3adaa58927e5d1b185ce65e796b86580102710a707fa2d0aedfd1` and `dc561abfb7f253a81d18597df1dabfabdf160e1d1bedd8a9cd0876842a25dc6d`. The first digest covers all three baseline epochs; only its first row is used above. Image-level predictions and checkpoints remain local.

The positive-only and shared pilot validation-prediction file SHA-256 values are respectively `1bc69b64c65a4ab75f471d3d1d686da44c1807d9d49af727b5ae2e82620bb3f4` and `95a3b80d01099d0060ca1785782d1ae911fc62ef5805df5a3eee288f9dc60af7`. Aggregate Brier, medians and reference-cutoff counts above were computed from those two files. Both prediction files cover the 2,401 fold-0 development paths exactly once, with labels and groups matching the manifest.

The source-balanced pilot's epoch-history SHA-256 is `349b0fffb29413ee3c05f7f050c9f1515018d905ac3e822c3c3fae89863190d7`; its validation-prediction SHA-256 is `8966d4580b17667f46fa4eaabe2f06bd6f082778cb5b58f5ca2461f6abac8add`. Its predictions also cover the 2,401 fold-0 development paths exactly once, with matching labels and groups.
