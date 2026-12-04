# Exploratory follow-up on development fold 4

This fold was selected **after** observing that it had the largest AP difference in the completed development comparison. The analysis is descriptive and cannot establish why the methods differed or how either would perform on new patients. This is not the consumed holdout and no new threshold or model was selected.

Both models were scored on the same 2,433 validation frames: 59 annotated positive and 2,374 negative. The manifest identifies 16 known groups containing positive frames and 3 known groups containing negative frames. These are linked source groups, not confirmed independent patients; the two group counts can overlap. Each model's best epoch was chosen using this same fold, making the scores optimistic for generalization.

| Measure | Weighted baseline, best epoch 2 | Positive-only balanced intervention, best epoch 1 |
|---|---:|---:|
| Average precision (AP) | 0.9119 | 0.2246 |
| ROC-AUC | 0.9805 | 0.7468 |
| Brier score | 0.3576 | 0.2306 |
| Median score among positive frames | approximately 1.0000 | 0.6827 |
| Median score among negative frames | 0.4032 | 0.3711 |

AP and ROC-AUC summarize ranking across score cutoffs; the balanced intervention ranked frames less well in this fold. Its lower Brier score does not reverse that ranking observation: Brier measures the squared distance between scores and labels and combines several aspects of prediction quality. None of the scores is a calibrated probability. The positive median in the baseline is rounded to four decimal places and does not mean every positive score was exactly 1.

At the **reference cutoff 0.5**, the weighted baseline flagged 58 of 59 positive frames and 1,084 of 2,374 negative frames; the balanced intervention flagged 40 positive and 910 negative frames. These counts illustrate how differently score cutoffs can behave in this development fold. They are not an operating-point recommendation, patient-level rates, or a new test evaluation. Both models produced many false positive frame flags at that reference cutoff.

The balanced intervention changed loss weighting, sampling, exact-negative deduplication and positive-only augmentation together, with different optimizer steps per epoch. It can introduce class-correlated visual artifacts and may crop annotations. The study cannot isolate which factor contributed to the fold difference, or rule out seed, training duration, source and score-scale effects. A controlled ablation and independent cohort are needed before drawing stronger conclusions. See the [complete comparison](imbalance_comparison.md), [rotation screen](rotation_cropping_analysis.md), [synthetic border probe](synthetic_border_probe.md), and [follow-up plan](../docs/imbalance_ablation_plan.md).

The verified manifest SHA-256 is `5dd806f19796402b87087e4d625c2962cc69fd8ae24ff09e4f223936d5a6c7c2`. The saved fold-4 prediction-file SHA-256 values are `aa7548ab3053dd2fb7ca210f710afd6207df136e2010655accc563cc1558c515` for the baseline and `a5429bac1aa5569ff578f21347e4e40f30f27c76efba3a5e79280bd8b9ea8482` for the intervention. The complete comparison script checks that both prediction files cover their validation fold exactly and recomputes AP; the additional numbers above were calculated from those verified prediction files. Individual predictions and checkpoints remain local.
