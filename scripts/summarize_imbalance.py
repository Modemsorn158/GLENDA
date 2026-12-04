"""Verify and summarize the completed development-only imbalance comparison."""
import argparse
import json
import tempfile
from pathlib import Path
from statistics import mean

from glenda.summarize_development import summarize


def execution_info(search, record):
    """Check environments and preserve aggregate training counts, without image paths."""
    common = None
    keys = ('device', 'torch_version', 'torchvision_version', 'sklearn_version', 'python_version', 'pretrained_weights_sha256')
    for trial_index, trial in enumerate(record['trials']):
        for fold in trial['folds']:
            config_file = search / f'trial_{trial_index:03d}' / f"fold_{fold['fold']}" / 'config.json'
            config = json.loads(config_file.read_text(encoding='utf-8'))
            execution = {key: config.get(key) for key in keys}
            if any(value is None for value in execution.values()):
                raise ValueError('Fold lacks execution or pretrained-weight provenance')
            if common is None:
                common = execution
            elif execution != common:
                raise ValueError('Fold execution environments or pretrained weights differ; investigate before comparing')
            for key in ('training_rows_before_dedup', 'training_rows_after_dedup',
                        'positive_draws_per_epoch', 'negative_draws_per_epoch'):
                if key in config:
                    fold[key] = config[key]
    return common


def run(search, manifest, output):
    # The generic summarizer checks all five folds, exact validation coverage,
    # recorded AP against predictions, and artifact fingerprints before writing.
    with tempfile.TemporaryDirectory(dir=search.parent) as tmp:
        intermediate = Path(tmp) / 'verified.md'
        summarize(search, manifest, intermediate)
        record = json.loads(intermediate.with_suffix('.json').read_text(encoding='utf-8'))
    trials = record['trials']
    modes = [(t['configuration'].get('balance_mode'), t['configuration'].get('weighted')) for t in trials]
    standard = [('none', True), ('augmented', False)]
    source_comparison = [('shared_augmentation', False), ('shared_source_balanced', False)]
    if modes not in (standard, standard + [('shared_augmentation', False)], source_comparison):
        raise ValueError('Unexpected imbalance-comparison configuration')
    common = [{k: v for k, v in t['configuration'].items() if k not in {'balance_mode', 'weighted'}} for t in trials]
    if any(config != common[0] for config in common[1:]):
        raise ValueError('Compared configurations differ in unexpected settings')
    record['execution'] = execution_info(search, record)
    lines = ['# Development-only imbalance comparison', '',
             'These are adaptively selected results on reused development folds, not independent or clinical performance estimates. '
             'The original holdout was not reevaluated. Unknown patient links and correlated frames remain limitations.', '',
             '| Approach | Fold 0 AP | Fold 1 AP | Fold 2 AP | Fold 3 AP | Fold 4 AP | Mean AP | Sample SD | Mean fold Brier | Best epochs |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    names = (('Shared frame-uniform sampling', 'Shared source-balanced sampling') if modes == source_comparison else
             ('Weighted baseline', 'Positive-only augmentation', 'Shared expanded-canvas augmentation'))
    for name, trial in zip(names, trials):
        folds = trial['folds']
        lines.append('| ' + name + ' | ' + ' | '.join(f"{fold['best_ap']:.4f}" for fold in folds) +
                     f" | {trial['mean_ap']:.4f} | {trial['sample_sd']:.4f} | " +
                     f"{mean(fold['brier'] for fold in folds):.4f} | " +
                     ', '.join(str(fold['best_epoch']) for fold in folds) + ' |')
    difference = trials[1]['mean_ap'] - trials[0]['mean_ap']
    comparison = (f'The descriptive difference in mean fold AP (source-balanced minus frame-uniform) is {difference:+.4f}. '
                  'These arms use the same draw budget and shared augmentation but select negative frames differently. '
                  'Video IDs are not necessarily independent patients.' if modes == source_comparison else
                  f'The descriptive difference in mean fold AP (positive-only augmentation minus baseline) is {difference:+.4f}. '
                  'The intervention changes sampling, deduplication, augmentation and loss together, and the number of optimizer steps per epoch differs; '
                  'the result cannot isolate the effect of any one change.')
    lines.extend(['', comparison + ' The same folds selected the best epochs, so these results are optimistic and do not establish generalization. '
                  'No independent test or clinical improvement is implied.', '',
                  'Mean Brier is an unweighted mean of fold scores, combines multiple properties and is not a standalone measure of calibration. '
                  'The accompanying JSON includes configurations, aggregate training counts, execution details and artifact fingerprints; raw predictions and checkpoints stay local.'])
    lines.extend(['', 'Average precision (AP) summarizes the precision–recall relationship across score cutoffs; it is not the fraction of positive frames detected at a fixed cutoff. '
                  'Brier score is the mean squared difference between each score and its 0/1 label, with lower values better under this measure. '
                  'Neither score proves that this research model is suitable for clinical use.'])
    differences = [(new['fold'], new['best_ap'] - old['best_ap'])
                   for old, new in zip(trials[0]['folds'], trials[1]['folds'])]
    largest_fold, largest_difference = max(differences, key=lambda item: abs(item[1]))
    lines.extend(['', f'In a post-hoc descriptive check, the largest absolute difference between the first two arms occurred in fold {largest_fold}: '
                  f'{largest_difference:+.4f} AP (second arm minus first). This selection was made after viewing the results; '
                  'it does not explain the cause or estimate performance on new patients.'])
    if modes != source_comparison:
        lines.extend(['', 'The positive-only augmentation can introduce class-correlated artifacts, and fixed-canvas rotation may crop annotated regions. '
                      'Development AP may therefore reflect shortcuts rather than the visual features of interest; the [rotation screen](rotation_cropping_analysis.md) '
                      'and [synthetic border probe](synthetic_border_probe.md) describe limited exploratory checks, not proof of a real-image shortcut.'])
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
