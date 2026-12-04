# Synthetic corner-border probe

This exploratory sanity check asks whether adding black corner patches changes the scores of three one-epoch pilot models. It uses **synthetic uniform-color images**, not GLENDA images, patients or held-out data. These flat images are far outside the intended image distribution, and the patches are simple artificial shapes rather than a faithful reproduction of every rotation border. The result cannot establish that a model uses a shortcut on real laparoscopic images or performs better clinically.

For each model, we generated the same 32 solid RGB images with seed 42. We made a paired copy of each image with black triangular patches in all four corners and left the remaining pixels unchanged. We then applied the normal deterministic inference preprocessing and compared the uncalibrated sigmoid scores. The table describes the mean paired difference, bordered score minus plain score; it does not describe a change in disease probability.

| One-fold pilot model | Mean plain score | Mean bordered score | Mean paired difference | Pairs where bordered score was higher |
|---|---:|---:|---:|---:|
| Positive-only augmentation | 0.4790 | 0.5525 | +0.0735 | 28 of 32 |
| Shared expanded-canvas augmentation | 0.5493 | 0.5606 | +0.0113 | 20 of 32 |
| Shared augmentation and source-balanced sampling | 0.5567 | 0.5576 | +0.0009 | 13 of 32 |

The positive-only pilot responds more strongly to this particular artificial input change on average. The models differ in training policy and were trained for only one epoch on one development fold. The values do not isolate a cause, establish statistical significance, or select a model. The direction and magnitude could change with different synthetic colors, patch shapes, seeds, model weights, or real images. In particular, an absence of a response here would not rule out a real-image shortcut. The [pilot report](imbalance_pilots.md) records the actual fold results and their limitations.

The [aggregate record](synthetic_border_probe.json) contains checkpoint hashes, seed and summary values, without images or image-level predictions. With private pilot checkpoints available, reproduce each arm with `python scripts/synthetic_border_probe.py <pilot-best.pt> <local-output.json> --count 32 --seed 42`. It checks the recorded inference contract and never opens the research image dataset.
