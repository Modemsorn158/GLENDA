# Development-only imbalance experiment

The original dataset, existing partitions and consumed holdout remain unchanged. This is an exploratory training intervention, not an increase in the number of independent patients or a new clinical evaluation. The previously reported holdout may not be reused for selecting or evaluating this intervention; a fresh independent cohort is required for that purpose.

The opt-in `balance_mode: augmented` applies only to the training portion after grouping and splitting. It keeps every positive frame and removes negative rows with identical verified SHA-256 byte hashes, retaining the first training occurrence. It does not discard merely similar frames, modify files, or deduplicate validation or test data. Each epoch draws every positive at least once and samples additional positive occurrences with replacement for three draws per positive frame. It draws up to three unique negative frames per positive draw, without replacement within the epoch, and resamples on subsequent epochs. Thus an epoch can omit many negative frames; coverage across epochs is not guaranteed. Each repeated positive can receive a different random horizontal flip, rotation up to 10 degrees, grayscale conversion (10% probability), and light Gaussian blur (10% probability). Rotation can introduce corners and color removal can obscure medically relevant cues, so these are experimental, not presumed label-preserving. Negative images keep the existing horizontal flip. Validation and inference retain the original deterministic transformation.

Use of an audited, hash-verified inventory and candidate-pair file is mandatory. Sampling and weighted loss are mutually exclusive to avoid accidentally compensating for imbalance twice. The predeclared comparison in `configs/imbalance_comparison.json` contrasts the historical weighted-loss approach with the combined intervention for three epochs per fold. This evaluates a package of changes: it cannot attribute any difference to deduplication, sampling, or a particular augmentation. It also changes the number of optimizer steps per epoch. Record training rows and sampled class counts alongside results, and compare development-fold AP and calibration diagnostics cautiously; these previously reused folds cannot provide an unbiased estimate of generalization. No new threshold or final model is implied. If evidence warrants further work, run separately controlled ablations and evaluate only on a fresh, independently collected cohort.

To run the comparison, use the same verified inputs as other searches:

```powershell
python -m glenda.cross_validate ..\read_only\raw outputs\splits\v2\manifest.csv configs\imbalance_comparison.json outputs\search\imbalance_comparison --inventory outputs\audit\inventory.csv --inventory-sha256 <TRUSTED_INVENTORY_SHA256> --candidates outputs\audit\near_duplicates.csv --candidates-sha256 <TRUSTED_CANDIDATES_SHA256>
```

Hash values must come from a separately trusted audit record, not merely be copied from potentially changed files. Outputs are private local artifacts and should not contain exported images. No claim of improvement is justified until a comparison has actually completed.

The [follow-up plan](imbalance_ablation_plan.md) describes possible controlled ablations and the constraints needed before an independent evaluation.
