"""Screen development annotation boxes for possible clipping from rotation."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def screen(manifest, coco, destination):
    with manifest.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    development_names = {Path(row['path']).name for row in rows
                         if row['partition'] == 'development' and row['label'] == '1'}
    if not development_names:
        raise ValueError('No development positive frames')
    data = json.loads(coco.read_text(encoding='utf-8'))
    images = {item['id']: item for item in data['images'] if item['file_name'] in development_names}
    if len(images) != len(development_names):
        raise ValueError('Development images do not match annotation records')
    annotations = [item for item in data['annotations'] if item['image_id'] in images]
    if set(images) != {item['image_id'] for item in annotations}:
        raise ValueError('A development image has no annotations')
    annotations_by_image = Counter(item['image_id'] for item in annotations)
    def at_angle(angle):
        radians = math.radians(angle)
        c, s = math.cos(radians), math.sin(radians)
        risky, risky_boxes = set(), 0
        polygon_risky, risky_polygons = set(), 0
        fully_outside = Counter()
        for item in annotations:
            image = images[item['image_id']]
            x, y, width, height = item['bbox']
            points = [((xx / image['width']) - .5, (yy / image['height']) - .5)
                      for xx in (x, x + width) for yy in (y, y + height)]
            # Image y coordinates increase downwards; positive angles rotate visually counterclockwise.
            rotated = [(c * px + s * py, -s * px + c * py) for px, py in points]
            if any(abs(px) > .5 + 1e-12 or abs(py) > .5 + 1e-12 for px, py in rotated):
                risky_boxes += 1
                risky.add(item['image_id'])
            polygons = item.get('segmentation')
            if not isinstance(polygons, list) or not polygons:
                raise ValueError('Polygon annotations are required')
            outline_points = []
            for polygon in polygons:
                if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
                    raise ValueError('Invalid polygon annotation')
                outline_points.extend(((polygon[i] / image['width']) - .5,
                                       (polygon[i + 1] / image['height']) - .5)
                                      for i in range(0, len(polygon), 2))
            outline = [(c * px + s * py, -s * px + c * py) for px, py in outline_points]
            if any(abs(px) > .5 + 1e-12 or abs(py) > .5 + 1e-12 for px, py in outline):
                risky_polygons += 1
                polygon_risky.add(item['image_id'])
            # A sufficient (not necessary) condition: every vertex is strictly
            # outside the same half-plane. Each polygon edge is then outside too.
            if any(all(sign * point[axis] > .5 + 1e-12 for point in outline)
                   for axis in (0, 1) for sign in (-1, 1)):
                fully_outside[item['image_id']] += 1
        return {'angle_degrees': angle, 'affected_images': len(risky),
                'affected_boxes': risky_boxes, 'polygon_affected_images': len(polygon_risky),
                'polygon_affected_annotations': risky_polygons,
                'definitely_outside_annotations_lower_bound': sum(fully_outside.values()),
                'images_with_all_annotations_definitely_outside_lower_bound': sum(
                    fully_outside[image_id] == count for image_id, count in annotations_by_image.items())}
    results = [at_angle(angle) for angle in (-10, -5, 5, 10)]
    grid = [at_angle(-9.5 + i) for i in range(20)]
    result = {'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
              'coco_sha256': hashlib.sha256(coco.read_bytes()).hexdigest(),
              'development_positive_images': len(images),
              'development_annotation_boxes': len(annotations), 'rotations': results,
              'uniform_rotation_grid': {'angles_degrees': [row['angle_degrees'] for row in grid],
                  'mean_polygon_affected_image_fraction': sum(row['polygon_affected_images'] for row in grid) / (len(grid) * len(images)),
                  'mean_box_affected_image_fraction': sum(row['affected_images'] for row in grid) / (len(grid) * len(images)),
                  'image_angle_combinations_all_annotations_outside_lower_bound': sum(
                      row['images_with_all_annotations_definitely_outside_lower_bound'] for row in grid)}}
    destination.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'coco', 'destination'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    screen(args.manifest, args.coco, args.destination)
