"""Verify and summarize the completed development-only imbalance comparison."""
import argparse
import json
import tempfile
from pathlib import Path
from statistics import mean

from glenda.summarize_development import summarize


def run(search, manifest, output):
    # The generic summarizer checks all five folds, exact validation coverage,
    # recorded AP against predictions, and artifact fingerprints before writing.
    with tempfile.TemporaryDirectory(dir=search.parent) as tmp:
        intermediate = Path(tmp) / 'verified.md'
        summarize(search, manifest, intermediate)
        record = json.loads(intermediate.with_suffix('.json').read_text(encoding='utf-8'))
    trials = record['trials']
    if (len(trials) not in (2, 3) or
            trials[0]['configuration'].get('balance_mode') != 'none' or
            trials[0]['configuration'].get('weighted') is not True or
            trials[1]['configuration'].get('balance_mode') != 'augmented' or
            trials[1]['configuration'].get('weighted') is not False or
            (len(trials) == 3 and (trials[2]['configuration'].get('balance_mode') != 'shared_augmentation' or
                                   trials[2]['configuration'].get('weighted') is not False))):
        raise ValueError('Expected the weighted baseline, augmented balancing, and optional shared augmentation')
    lines = ['# Development-only imbalance comparison', '',
             'These are adaptively selected results on reused development folds, not independent or clinical performance estimates. '
             'The original holdout was not reevaluated. Unknown patient links and correlated frames remain limitations.', '',
             '| Approach | Fold 0 AP | Fold 1 AP | Fold 2 AP | Fold 3 AP | Fold 4 AP | Mean AP | Sample SD | Mean fold Brier | Best epochs |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    names = ('Weighted baseline', 'Positive-only augmentation', 'Shared expanded-canvas augmentation')
    for name, trial in zip(names, trials):
        folds = trial['folds']
        lines.append('| ' + name + ' | ' + ' | '.join(f"{fold['best_ap']:.4f}" for fold in folds) +
                     f" | {trial['mean_ap']:.4f} | {trial['sample_sd']:.4f} | " +
                     f"{mean(fold['brier'] for fold in folds):.4f} | " +
                     ', '.join(str(fold['best_epoch']) for fold in folds) + ' |')
    difference = trials[1]['mean_ap'] - trials[0]['mean_ap']
    lines.extend(['', f'The descriptive difference in mean fold AP (positive-only augmentation minus baseline) is {difference:+.4f}. '
                  'The same folds selected the best epochs, so these results are optimistic and do not establish generalization. '
                  'The intervention changes sampling, deduplication, augmentation and loss together, and the number of optimizer steps per epoch differs; '
                  'the result cannot isolate the effect of any one change. No independent test or clinical improvement is implied.', '',
                  'Mean Brier is an unweighted mean of fold scores, combines multiple properties and is not a standalone measure of calibration. '
                  'The accompanying JSON includes configurations, fold histories and aggregate fingerprints; raw predictions and checkpoints stay local.'])
    if len(trials) == 3:
        shared_difference = trials[2]['mean_ap'] - trials[1]['mean_ap']
        lines.extend(['', f'The descriptive difference in mean fold AP (shared minus positive-only augmentation) is {shared_difference:+.4f}. '
                      'These arms differ in both which classes are augmented and whether the rotation canvas is expanded; '
                      'the result cannot isolate either change and is not an independent assessment.'])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    output.with_suffix('.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('search', 'manifest', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.search, args.manifest, args.output)
