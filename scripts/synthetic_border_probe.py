"""Probe pilot score sensitivity to synthetic black corners, without medical images."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from glenda.dataset import inference_contract, preprocessing
from glenda.models import build_model


def probe(checkpoint, output, count, seed):
    if count < 1:
        raise ValueError('Count must be positive')
    if output.exists():
        raise FileExistsError('Refusing to overwrite an existing output or checkpoint')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    config = saved['config']
    if config.get('inference_contract') != inference_contract():
        raise ValueError('Checkpoint inference contract differs from the current transform')
    model = build_model(config['architecture'], config['fine_tuning'], pretrained=False)
    model.load_state_dict(saved['state_dict']); model.eval()
    rng = np.random.default_rng(seed)
    convert = preprocessing(False)
    plain, bordered = [], []
    for color in rng.integers(40, 216, size=(count, 3)):
        first = Image.new('RGB', (224, 224), tuple(int(x) for x in color))
        second = first.copy(); draw = ImageDraw.Draw(second)
        for points in [[(0, 0), (40, 0), (0, 4)], [(223, 0), (183, 0), (223, 4)],
                       [(0, 223), (40, 223), (0, 219)], [(223, 223), (183, 223), (223, 219)]]:
            draw.polygon(points, fill=(0, 0, 0))
        plain.append(convert(first)); bordered.append(convert(second))
    def scores(images):
        values = []
        with torch.no_grad():
            for start in range(0, count, 8):
                logits = model(torch.stack(images[start:start+8])).flatten()
                values.extend(torch.sigmoid(logits).tolist())
        return np.asarray(values)
    a, b = scores(plain), scores(bordered)
    delta = b - a
    result = {'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              'count': count, 'seed': seed, 'mean_plain_score': float(a.mean()),
              'mean_bordered_score': float(b.mean()), 'mean_paired_difference': float(delta.mean()),
              'median_paired_difference': float(np.median(delta)),
              'pairs_with_higher_bordered_score': int((delta > 0).sum()),
              'note': 'Synthetic uniform colors, not medical images or evidence of a clinical shortcut.'}
    with output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path); parser.add_argument('output', type=Path)
    parser.add_argument('--count', type=int, default=32); parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args(); probe(args.checkpoint, args.output, args.count, args.seed)
