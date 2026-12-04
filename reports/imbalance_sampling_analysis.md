# How the imbalance sampler covers negative videos

This is a simulation of training-row selections, not a model-training experiment or evidence of improved accuracy. It uses the five existing development folds, the audited inventory and seeds 0–99. The test partition and image pixels were not read. The source unit here is a video ID, not a confirmed independent patient. The split and audit limitations still apply.

For each fold, the current sampler removes byte-identical negative training frames and draws up to three negative frames for each positive draw without replacement within an epoch. We simulated three epochs and recorded how many distinct retained negative frames were drawn at least once and what fraction of all negative draws came from the most frequently drawn video. Values below are means over the 100 seeds. A hypothetical alternative draws the same total number of negative frames per epoch, allocating them as evenly as possible across available videos without repeating a frame in that epoch. It is a simulation only: it has not been added to training or tested on model performance.

| Fold | Retained negative frames | Negative videos | Current: frames seen | Current: largest video share | Hypothetical: frames seen | Hypothetical: largest video share |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 8,085 | 12 | 60.3% | 30.6% | 49.1% | 8.4% |
| 1 | 7,696 | 13 | 62.6% | 24.8% | 52.3% | 8.0% |
| 2 | 8,942 | 12 | 56.0% | 27.7% | 43.9% | 8.7% |
| 3 | 8,929 | 11 | 56.1% | 27.8% | 44.5% | 9.7% |
| 4 | 8,052 | 12 | 60.6% | 30.7% | 49.4% | 8.7% |

The current approach reduces class imbalance per epoch but does not balance the sources of negative frames. All available negative video IDs appeared at least once in every simulated three-epoch run, but the largest one still supplied about one-quarter to one-third of the draws. The hypothetical source-aware allocation reduced the largest video's share to about 8–10%, at the cost of seeing fewer distinct negative frames across three epochs. It would also change the training distribution, may repeat frames from small videos across epochs, and may not suit deployment conditions. Neither simulation establishes which method detects disease-related features better or generalizes to new patients. An appropriate next step is a controlled development-only ablation, then a separately collected external evaluation; do not reuse the consumed holdout.

Reproduce the aggregate-only record with `python scripts/analyze_imbalance_sampling.py outputs/splits/v2/manifest.csv outputs/audit/inventory.csv outputs/search/imbalance_sampling_analysis.json --simulations 100`. The [recorded results](imbalance_sampling_analysis.json) include the manifest and inventory hashes, seed count and per-fold values. The script does not verify the trustworthiness of those inputs; compare their hashes to independently preserved audit records before relying on a new run. No image or video identifiers are included in the report.
