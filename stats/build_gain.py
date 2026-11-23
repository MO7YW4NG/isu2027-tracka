"""Coarse per-scene grids for the translator's low-frequency gain field (gain.json): for each public paired
scene, the real photo and the colour-calibrated simulated image box-averaged to a coarse grid, and the real photo's fine-scale grey contrast at 960 x 540. The translator
averages them over the public scenes, always leaving out the scene being translated.
usage: build_gain.py <data dir> <translator dir> [N M]  (the shipped gain.json uses a 20 x 11 grid)"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

data, sub = Path(sys.argv[1]), Path(sys.argv[2])
luts = np.asarray(json.loads((sub / 'ta_params.json').read_text())['luts'], np.float32)
N, M = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (20, 11)
stems = [f'sample_{i:05d}' for i in range(30)]
real, inp, contrast = [], [], []
for s in stems:
    full = Image.open(data / 'real' / f'{s}_real.jpg').convert('RGB')
    g = np.asarray(full.resize((960, 540), Image.BILINEAR).convert('L'), np.float64)
    contrast.append(round(float(np.mean([np.mean((g[:, d:] - g[:, :-d]) ** 2) for d in (1, 2, 3)])), 3))
    r = full.resize((N, M), Image.BOX)
    sim = np.asarray(Image.open(data / 'images' / f'{s}_sim.png').convert('RGB'), np.float32)
    x = np.stack([luts[c][sim[..., c].astype(np.int64)] for c in range(3)], -1)
    i = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8)).resize((N, M), Image.BOX)
    real.append(np.round(np.asarray(r, np.float64), 2).tolist())
    inp.append(np.round(np.asarray(i, np.float64), 2).tolist())
(sub / 'gain.json').write_text(json.dumps({'grid': [N, M], 'stems': stems, 'real': real, 'inp': inp, 'contrast': contrast}))
print('wrote', sub / 'gain.json', (sub / 'gain.json').stat().st_size, 'bytes')
