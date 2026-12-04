import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


source = Path(__file__).resolve().parents[1] / 'scripts' / 'analyze_rotation_cropping.py'
spec = importlib.util.spec_from_file_location('rotation_screen', source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class RotationScreenTests(unittest.TestCase):
    def test_uses_only_positive_development_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, coco, result = root / 'manifest.csv', root / 'coco.json', root / 'out.json'
            with manifest.open('w', encoding='utf-8', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=['path', 'partition', 'label'])
                writer.writeheader()
                writer.writerows([{'path': 'pathology/edge.jpg', 'partition': 'development', 'label': '1'},
                                  {'path': 'pathology/center.jpg', 'partition': 'development', 'label': '1'},
                                  {'path': 'pathology/corner.jpg', 'partition': 'development', 'label': '1'},
                                  {'path': 'pathology/test.jpg', 'partition': 'test', 'label': '1'}])
            data = {'images': [{'id': i, 'file_name': name, 'width': 100, 'height': 100}
                               for i, name in enumerate(['edge.jpg', 'center.jpg', 'corner.jpg', 'test.jpg'])],
                    'annotations': [{'image_id': 0, 'bbox': [0, 0, 20, 20], 'segmentation': [[0, 0, 20, 0, 20, 20, 0, 20]]},
                                    {'image_id': 1, 'bbox': [40, 40, 20, 20], 'segmentation': [[40, 40, 60, 40, 60, 60, 40, 60]]},
                                    {'image_id': 2, 'bbox': [0, 0, 1, 1], 'segmentation': [[0, 0, 1, 0, 1, 1, 0, 1]]},
                                    {'image_id': 3, 'bbox': [0, 0, 100, 100], 'segmentation': [[0, 0, 100, 0, 100, 100, 0, 100]]}]}
            coco.write_text(json.dumps(data), encoding='utf-8')
            module.screen(manifest, coco, result)
            measured = json.loads(result.read_text(encoding='utf-8'))
            self.assertEqual(measured['development_positive_images'], 3)
            self.assertEqual(measured['development_annotation_boxes'], 3)
            self.assertTrue(all(row['affected_images'] == 2 for row in measured['rotations']))
            self.assertTrue(all(row['polygon_affected_images'] == 2 for row in measured['rotations']))
            self.assertTrue(all(row['images_with_all_annotations_definitely_outside_lower_bound'] == 1 for row in measured['rotations']))
            self.assertAlmostEqual(measured['uniform_rotation_grid']['mean_polygon_affected_image_fraction'], 2 / 3)


if __name__ == '__main__':
    unittest.main()
