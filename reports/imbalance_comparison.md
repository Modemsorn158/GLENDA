# Development-only imbalance comparison

These are adaptively selected results on reused development folds, not independent or clinical performance estimates. The original holdout was not reevaluated. Unknown patient links and correlated frames remain limitations.

| Approach | Fold 0 AP | Fold 1 AP | Fold 2 AP | Fold 3 AP | Fold 4 AP | Mean AP | Sample SD | Mean fold Brier | Best epochs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Weighted baseline | 0.5663 | 0.6503 | 0.7465 | 0.7351 | 0.9119 | 0.7220 | 0.1287 | 0.3484 | 2, 3, 1, 3, 2 |
| Positive-only augmentation | 0.6032 | 0.5831 | 0.8593 | 0.5283 | 0.2246 | 0.5597 | 0.2266 | 0.0926 | 1, 1, 2, 2, 1 |

The descriptive difference in mean fold AP (positive-only augmentation minus baseline) is -0.1623. The intervention changes sampling, deduplication, augmentation and loss together, and the number of optimizer steps per epoch differs; the result cannot isolate the effect of any one change. The same folds selected the best epochs, so these results are optimistic and do not establish generalization. No independent test or clinical improvement is implied.

Mean Brier is an unweighted mean of fold scores, combines multiple properties and is not a standalone measure of calibration. The accompanying JSON includes configurations, aggregate training counts, execution details and artifact fingerprints; raw predictions and checkpoints stay local.

Average precision (AP) summarizes the precision–recall relationship across score cutoffs; it is not the fraction of positive frames detected at a fixed cutoff. Brier score is the mean squared difference between each score and its 0/1 label, with lower values better under this measure. Neither score proves that this research model is suitable for clinical use.

In a post-hoc descriptive check, the largest absolute difference between the first two arms occurred in fold 4: -0.6873 AP (second arm minus first). This selection was made after viewing the results; it does not explain the cause or estimate performance on new patients.

The positive-only augmentation can introduce class-correlated artifacts, and fixed-canvas rotation may crop annotated regions. Development AP may therefore reflect shortcuts rather than the visual features of interest; the [rotation screen](rotation_cropping_analysis.md) and [synthetic border probe](synthetic_border_probe.md) describe limited exploratory checks, not proof of a real-image shortcut.
