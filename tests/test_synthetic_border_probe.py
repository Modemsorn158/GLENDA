import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from glenda.dataset import inference_contract


source = Path(__file__).resolve().parents[1] / 'scripts' / 'synthetic_border_probe.py'
spec = importlib.util.spec_from_file_location('synthetic_border_probe', source)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


class BorderProbeTests(unittest.TestCase):
    def test_synthetic_pairs_and_contract_validation(self):
        class CornerModel(torch.nn.Module):
            def forward(self, images):
                return images[:, :, 0, 0].mean(dim=1, keepdim=True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); checkpoint = root / 'model.pt'; output = root / 'result.json'
            config = {'architecture': 'probe', 'fine_tuning': 'frozen', 'inference_contract': inference_contract()}
            torch.save({'config': config, 'state_dict': {}}, checkpoint)
            with patch.object(module, 'build_model', return_value=CornerModel()):
                module.probe(checkpoint, output, 4, 42)
            result = json.loads(output.read_text(encoding='utf-8'))
            self.assertEqual(result['count'], 4)
            self.assertEqual(result['pairs_with_higher_bordered_score'], 0)
            self.assertLess(result['mean_paired_difference'], 0)
            with self.assertRaises(FileExistsError):
                module.probe(checkpoint, checkpoint, 4, 42)
            config['inference_contract']['color'] = 'BGR'
            torch.save({'config': config, 'state_dict': {}}, checkpoint)
            with self.assertRaisesRegex(ValueError, 'inference contract'):
                module.probe(checkpoint, root / 'other.json', 4, 42)


if __name__ == '__main__':
    unittest.main()
