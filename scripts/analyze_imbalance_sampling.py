"""Describe training sampling coverage using development metadata only."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from glenda.dataset import BalancedTrainingSampler, DevelopmentDataset


def analyze(manifest, inventory, output, simulations):
    if simulations < 1:
        raise ValueError('At least one simulation is required')
    with inventory.open(encoding='utf-8', newline='') as handle:
        inventory_rows = list(csv.DictReader(handle))
    indexed = {row['path']: row for row in inventory_rows}
    if len(indexed) != len(inventory_rows):
        raise ValueError('Duplicate paths in inventory')
    folds = []
    for fold in range(5):
        dataset = DevelopmentDataset(Path('.'), manifest, fold, True, 'augmented', inventory)
        negatives = [row for row in dataset.rows if row['label'] == '0']
        videos = Counter(indexed[row['path']]['video_id'] for row in negatives)
        if not videos or '' in videos:
            raise ValueError('Negative video IDs are required')
        observed, largest_share, videos_seen = [], [], []
        alternative_observed, alternative_largest = [], []
        by_video = {}
        for index, row in enumerate(dataset.rows):
            if row['label'] == '0':
                by_video.setdefault(indexed[row['path']]['video_id'], []).append(index)
        for seed in range(simulations):
            sampler = BalancedTrainingSampler(dataset.rows, seed)
            visited, counts = set(), Counter()
            for _ in range(3):
                for index in sampler:
                    row = dataset.rows[index]
                    if row['label'] == '0':
                        visited.add(index)
                        counts[indexed[row['path']]['video_id']] += 1
            observed.append(len(visited) / len(negatives))
            largest_share.append(max(counts.values()) / sum(counts.values()))
            videos_seen.append(len(counts))
            # Hypothetical capped round-robin allocation, not a training run.
            rng = np.random.default_rng(seed)
            alternative_visited, alternative_counts = set(), Counter()
            for _ in range(3):
                pools = {video: rng.permutation(indices).tolist() for video, indices in by_video.items()}
                active = list(pools)
                remaining = sampler.negative_draws
                while remaining and active:
                    for video in rng.permutation(active):
                        alternative_visited.add(pools[video].pop())
                        alternative_counts[video] += 1
                        remaining -= 1
                        if not remaining:
                            break
                    active = [video for video in active if pools[video]]
            alternative_observed.append(len(alternative_visited) / len(negatives))
            alternative_largest.append(max(alternative_counts.values()) / sum(alternative_counts.values()))
        folds.append({'fold': fold, 'training_rows_before_dedup': dataset.original_training_count,
                      'negative_unique_frames': len(negatives),
                      'negative_videos': len(videos),
                      'largest_negative_video_frame_share': max(videos.values()) / len(negatives),
                      'three_epoch_negative_coverage_mean': float(np.mean(observed)),
                      'three_epoch_negative_coverage_min': float(min(observed)),
                      'three_epoch_negative_coverage_max': float(max(observed)),
                      'largest_negative_video_draw_share_mean': float(np.mean(largest_share)),
                      'source_balanced_coverage_mean': float(np.mean(alternative_observed)),
                      'source_balanced_largest_video_share_mean': float(np.mean(alternative_largest)),
                      'negative_videos_seen_min': min(videos_seen)})
    result = {'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
              'inventory_sha256': hashlib.sha256(inventory.read_bytes()).hexdigest(),
              'simulations': simulations, 'epochs': 3, 'folds': folds}
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['manifest', 'inventory', 'output']:
        parser.add_argument(name, type=Path)
    parser.add_argument('--simulations', type=int, default=100)
    args = parser.parse_args()
    analyze(args.manifest, args.inventory, args.output, args.simulations)
