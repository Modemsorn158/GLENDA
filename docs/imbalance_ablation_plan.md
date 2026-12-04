# Follow-up study for class imbalance

This is a proposed follow-up written after the sampling and geometry screens; it is not a preregistered independent study and no results are claimed here. The current combined comparison and the consumed internal holdout have already informed project decisions. Use the existing grouped development folds for exploratory comparisons only, and reserve a genuinely independent cohort for a frozen final evaluation.

## Questions

The current comparison changes positive oversampling, negative sampling, exact-negative deduplication, augmentation and the loss at the same time. It cannot determine which change matters. A follow-up should compare the components while keeping architecture, optimizer, seed set, split, data verification, validation images, initial weights and compute budget explicit:

1. Establish an unweighted, no-resampling reference and a weighted-loss reference.
2. Compare class-ratio sampling with and without training-only exact-negative deduplication, with unweighted loss in both arms.
3. On the same sampling and loss policy, compare no added positive augmentation, mirroring, mirroring plus rotation, and optionally grayscale or blur as separate arms. The existing baseline already uses horizontal flipping on all training images; a mirror-free reference requires an explicitly implemented transform rather than relabeling that baseline.
4. Compare frame-uniform negative sampling with a separately implemented, capped video-aware negative sampler at the same class-draw budget and without repeating a negative within one epoch. The [simulation](../reports/imbalance_sampling_analysis.md) shows a trade-off, not model effectiveness.
5. If comparing cropping-preserving rotation or aspect-ratio-preserving padding, define the exact transform and consider visible borders and other shortcuts. The [geometry screen](../reports/rotation_cropping_analysis.md) flags bounding boxes that may extend beyond the current fixed canvas; it does not prove lesion cropping.

Implement these configurations explicitly before running them; most of the arms above are not available in the current training command. Avoid changing a running study's source files. Predefine a small number of primary comparisons and run a separate study directory with source and input fingerprints. A full factorial design may be too expensive; if resources are limited, prioritize the rotation-free and source-sampling comparisons and report the resulting narrower scope.

## Budget and evaluation

Match total optimizer steps or image draws when asking a causal question about the training policy: an epoch under the current sampler processes fewer frames than an epoch of ordinary shuffling. Also report epochs, draws, unique-frame coverage, video-source proportions, wall time, seed, hardware, and the exact transformations. Equal steps and equal data coverage are different goals, so state which is matched. Repeat prespecified seeds where feasible; folds and seeds from the same dataset are not independent patients.

Compute average precision, ROC-AUC, Brier score and score distributions on unchanged development validation folds; report class and source counts. Explain that AP depends on prevalence and Brier combines multiple properties, and do not treat raw scores as calibrated probabilities. Report per-fold results and variability rather than only the best configuration. If choosing epochs or settings based on those same folds, label the resulting scores as selection statistics. For a less biased estimate of a selection procedure, contain all selection, stopping and threshold setting inside nested, patient- or source-grouped cross-validation when reliable identities and adequate independent groups exist.

Document possible distribution changes and clinically implausible transformations with domain experts. Before any independent evaluation, obtain verified patient-to-video mappings and more independently collected positive and negative cases, set the intended use and operating requirement, reserve separate calibration data, freeze all model choices and threshold, and record a fresh protocol. Report uncertainty at a defensible patient or source unit when sufficient independent units exist. None of these comparisons turns augmented frames into independent cases or justifies clinical use.
