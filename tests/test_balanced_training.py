import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image
from torchvision import transforms
from glenda.dataset import BalancedTrainingSampler, DevelopmentDataset, SourceBalancedTrainingSampler, inference_contract
from glenda.train_fold import train


class BalancedTrainingTests(unittest.TestCase):
    def test_dedup_is_training_only_and_uses_exact_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, inventory = root / 'manifest.csv', root / 'inventory.csv'
            rows = [
                dict(path='p1', label='1', group='p1', partition='development', cv_fold='1'),
                dict(path='p2', label='1', group='p2', partition='development', cv_fold='1'),
                dict(path='n1', label='0', group='n', partition='development', cv_fold='1'),
                dict(path='n2', label='0', group='n', partition='development', cv_fold='1'),
                dict(path='vn', label='0', group='vn', partition='development', cv_fold='0'),
                dict(path='vp', label='1', group='vp', partition='development', cv_fold='0'),
                dict(path='test', label='0', group='test', partition='test', cv_fold=''),
            ]
            with manifest.open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
            with inventory.open('w', newline='', encoding='utf-8') as f:
                w = csv.DictWriter(f, fieldnames=['path', 'label', 'sha256', 'video_id']); w.writeheader()
                for i, row in enumerate(rows):
                    w.writerow({'path': row['path'], 'label': row['label'], 'sha256': ('a' if row['path'] in ('n1','n2') else str(i)) * 64, 'video_id': 'video-' + row['path']})
            train = DevelopmentDataset(root, manifest, 0, True, 'augmented', inventory)
            validation = DevelopmentDataset(root, manifest, 0, False)
            self.assertEqual([r['path'] for r in train.rows], ['p1', 'p2', 'n1'])
            self.assertEqual([r['path'] for r in validation.rows], ['vn', 'vp'])
            self.assertEqual(train.original_training_count, 4)
            source_train = DevelopmentDataset(root, manifest, 0, True, 'shared_source_balanced', inventory)
            self.assertEqual([r['video_id'] for r in source_train.rows if r['label'] == '0'], ['video-n1'])
            self.assertEqual([r['path'] for r in source_train.rows], ['p1', 'p2', 'n1'])
            with self.assertRaisesRegex(ValueError, 'only allowed'):
                DevelopmentDataset(root, manifest, 0, False, 'augmented', inventory)
            self.assertEqual(inference_contract()['color'], 'RGB')

    def test_sampler_counts_coverage_and_seeded_epochs(self):
        rows = [{'label': '1'} for _ in range(4)] + [{'label': '0'} for _ in range(60)]
        a, b = BalancedTrainingSampler(rows, 42), BalancedTrainingSampler(rows, 42)
        first, second = list(a), list(a)
        self.assertEqual(first, list(b)); self.assertEqual(second, list(b))
        self.assertNotEqual(first, second)
        self.assertEqual(sum(i < 4 for i in first), 12)
        self.assertEqual(len(first), 48)
        self.assertTrue(set(range(4)).issubset(first))
        negatives = [i for i in first if i >= 4]
        self.assertEqual(len(negatives), len(set(negatives)))

    def test_shared_augmentation_is_applied_to_both_classes_only_in_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest = root / 'manifest.csv'; inventory = root / 'inventory.csv'
            rows = []
            for name, label, fold in [('positive.png', '1', '1'), ('negative.png', '0', '1'),
                                      ('val-positive.png', '1', '0'), ('val-negative.png', '0', '0')]:
                image = Image.new('RGB', (40, 30), (135, 60, 200))
                image.putpixel((0, 0), (255, 0, 0)); image.save(root / name)
                rows.append({'path': name, 'label': label, 'group': name,
                             'partition': 'development', 'cv_fold': fold})
            with manifest.open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
            with inventory.open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=['path', 'label', 'sha256']); writer.writeheader()
                for i, row in enumerate(rows):
                    writer.writerow({'path': row['path'], 'label': row['label'], 'sha256': str(i) * 64})
            train = DevelopmentDataset(root, manifest, 0, True, 'shared_augmentation', inventory)
            validation = DevelopmentDataset(root, manifest, 0, False)
            torch.manual_seed(123); positive, _, _ = train[0]
            torch.manual_seed(123); negative, _, _ = train[1]
            self.assertEqual(tuple(positive.shape), (3, 224, 224))
            self.assertTrue(torch.equal(positive, negative))
            self.assertTrue(train.shared_transform.transforms[2].expand)
            historical = DevelopmentDataset(root, manifest, 0, True, 'augmented', inventory)
            with patch.object(transforms.RandomRotation, 'get_params', return_value=10.0), \
                 patch.object(transforms.RandomHorizontalFlip, 'forward', lambda _self, image: image), \
                 patch.object(transforms.RandomGrayscale, 'forward', lambda _self, image: image), \
                 patch.object(transforms.RandomApply, 'forward', lambda _self, image: image):
                preserved, _, _ = train[0]
                clipped, _, _ = historical[0]
            def red_pixels(image):
                return ((image[0] > 1.0) & (image[1] < -1.0) & (image[2] < -1.0)).sum().item()
            self.assertGreater(red_pixels(preserved), 0)
            self.assertEqual(red_pixels(clipped), 0)
            torch.manual_seed(1); val_a, _, _ = validation[0]
            torch.manual_seed(2); val_b, _, _ = validation[0]
            self.assertTrue(torch.equal(val_a, val_b))
            with self.assertRaisesRegex(ValueError, 'only allowed'):
                DevelopmentDataset(root, manifest, 0, False, 'shared_augmentation', inventory)

    def test_source_balancing_respects_capacity_and_never_repeats_negatives_in_epoch(self):
        from collections import Counter
        rows = ([{'label': '1'} for _ in range(2)] +
                [{'label': '0', 'video_id': 'a'} for _ in range(100)] +
                [{'label': '0', 'video_id': 'b'} for _ in range(100)] +
                [{'label': '0', 'video_id': 'c'} for _ in range(2)])
        sampler = SourceBalancedTrainingSampler(rows, 17)
        indices = list(sampler)
        self.assertEqual(indices, list(SourceBalancedTrainingSampler(rows, 17)))
        negatives = [i for i in indices if rows[i]['label'] == '0']
        counts = Counter(rows[i]['video_id'] for i in negatives)
        self.assertEqual(len(negatives), 18)
        self.assertEqual(len(set(negatives)), len(negatives))
        self.assertEqual(counts, {'a': 8, 'b': 8, 'c': 2})
        next_epoch = list(sampler)
        self.assertNotEqual(indices, next_epoch)
        next_negatives = [i for i in next_epoch if rows[i]['label'] == '0']
        self.assertEqual(len(next_negatives), len(set(next_negatives)))
        self.assertEqual(Counter(rows[i]['video_id'] for i in next_negatives), counts)
        with self.assertRaisesRegex(ValueError, 'video IDs'):
            SourceBalancedTrainingSampler([{'label': '1'}, {'label': '0'}], 17)

    def test_balanced_modes_reject_simultaneous_weighted_loss_before_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); raw = root / 'raw'; raw.mkdir()
            for mode in ('augmented', 'shared_augmentation', 'shared_source_balanced'):
                args = SimpleNamespace(raw=raw, output=root / mode, weights_cache=root / 'cache',
                                       inventory=root / 'inventory', inventory_sha256='x',
                                       candidates=root / 'candidates', candidates_sha256='y',
                                       random_init=True, seed=42, cpu=True, weighted=True,
                                       balance_mode=mode, manifest=root / 'manifest', fold=0)
                with patch('glenda.verify_data.verify'):
                    with self.assertRaisesRegex(ValueError, 'unweighted loss'):
                        train(args)
                self.assertFalse(args.output.exists())
