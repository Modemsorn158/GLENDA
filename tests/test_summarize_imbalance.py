import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


source = Path(__file__).resolve().parents[1] / 'scripts' / 'summarize_imbalance.py'
spec = importlib.util.spec_from_file_location('imbalance_report', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ImbalanceReportTests(unittest.TestCase):
    def test_report_identifies_both_conditions_and_fold_means(self):
        def verified(_search, _manifest, intermediate):
            def trial(mode, weighted, ap):
                return {'configuration': {'balance_mode': mode, 'weighted': weighted},
                        'mean_ap': ap, 'sample_sd': 0.0,
                        'folds': [{'best_ap': ap, 'brier': 0.2, 'best_epoch': 1} for _ in range(5)]}
            result = {'trials': [trial('none', True, 0.4), trial('augmented', False, 0.6)]}
            intermediate.with_suffix('.json').write_text(json.dumps(result), encoding='utf-8')

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); search = root / 'search'; search.mkdir()
            with patch.object(module, 'summarize', side_effect=verified):
                module.run(search, root / 'manifest', root / 'summary.md')
            result = (root / 'summary.md').read_text(encoding='utf-8')
            self.assertIn('Weighted baseline', result)
            self.assertIn('Positive-only augmentation', result)
            self.assertIn('+0.2000', result)
            self.assertIn('not independent', result)
            self.assertEqual(len(json.loads((root / 'summary.json').read_text())['trials']), 2)

    def test_report_accepts_shared_augmentation_as_third_arm(self):
        def verified(_search, _manifest, intermediate):
            def trial(mode, weighted, ap):
                return {'configuration': {'balance_mode': mode, 'weighted': weighted},
                        'mean_ap': ap, 'sample_sd': 0.0,
                        'folds': [{'best_ap': ap, 'brier': 0.2, 'best_epoch': 1} for _ in range(5)]}
            result = {'trials': [trial('none', True, 0.4), trial('augmented', False, 0.6),
                                 trial('shared_augmentation', False, 0.5)]}
            intermediate.with_suffix('.json').write_text(json.dumps(result), encoding='utf-8')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); search = root / 'search'; search.mkdir()
            with patch.object(module, 'summarize', side_effect=verified):
                module.run(search, root / 'manifest', root / 'summary.md')
            report = (root / 'summary.md').read_text(encoding='utf-8')
            self.assertIn('Shared expanded-canvas augmentation', report)
            self.assertIn('-0.1000', report)
            self.assertIn('cannot isolate either change', report)

    def test_report_labels_source_sampling_comparison(self):
        def verified(_search, _manifest, intermediate):
            def trial(mode, ap):
                return {'configuration': {'balance_mode': mode, 'weighted': False},
                        'mean_ap': ap, 'sample_sd': 0.0,
                        'folds': [{'best_ap': ap, 'brier': 0.2, 'best_epoch': 1} for _ in range(5)]}
            result = {'trials': [trial('shared_augmentation', 0.4), trial('shared_source_balanced', 0.6)]}
            intermediate.with_suffix('.json').write_text(json.dumps(result), encoding='utf-8')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); search = root / 'search'; search.mkdir()
            with patch.object(module, 'summarize', side_effect=verified):
                module.run(search, root / 'manifest', root / 'summary.md')
            report = (root / 'summary.md').read_text(encoding='utf-8')
            self.assertIn('Shared source-balanced sampling', report)
            self.assertIn('source-balanced minus frame-uniform', report)
            self.assertIn('not necessarily independent patients', report)


if __name__ == '__main__':
    unittest.main()
