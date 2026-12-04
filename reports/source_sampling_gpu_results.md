# Development-only imbalance comparison

These are adaptively selected results on reused development folds, not independent or clinical performance estimates. The original holdout was not reevaluated. Unknown patient links and correlated frames remain limitations.

| Approach | Fold 0 AP | Fold 1 AP | Fold 2 AP | Fold 3 AP | Fold 4 AP | Mean AP | Sample SD | Mean fold Brier | Best epochs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Shared frame-uniform sampling | 0.4573 | 0.5683 | 0.7603 | 0.7702 | 0.8267 | 0.6765 | 0.1566 | 0.3935 | 1, 2, 2, 3, 3 |
| Shared source-balanced sampling | 0.4592 | 0.5027 | 0.8017 | 0.7095 | 0.8804 | 0.6707 | 0.1841 | 0.3921 | 1, 1, 3, 2, 2 |

The descriptive difference in mean fold AP (source-balanced minus frame-uniform) is -0.0058. These arms use the same draw budget and shared augmentation but select negative frames differently. Video IDs are not necessarily independent patients. The same folds selected the best epochs, so these results are optimistic and do not establish generalization. No independent test or clinical improvement is implied.

Mean Brier is an unweighted mean of fold scores, combines multiple properties and is not a standalone measure of calibration. The accompanying JSON includes configurations, aggregate training counts, execution details and artifact fingerprints; raw predictions and checkpoints stay local.

Average precision (AP) summarizes the precision–recall relationship across score cutoffs; it is not the fraction of positive frames detected at a fixed cutoff. Brier score is the mean squared difference between each score and its 0/1 label, with lower values better under this measure. Neither score proves that this research model is suitable for clinical use.

In a post-hoc descriptive check, the largest absolute difference between the first two arms occurred in fold 1: -0.0656 AP (second arm minus first). This selection was made after viewing the results; it does not explain the cause or estimate performance on new patients.
