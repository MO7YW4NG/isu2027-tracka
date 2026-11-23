"""Tone targets for the translator's `tone` base op (tone.json): for each public paired scene (sample_00000..29
only), the 1024-point quantile function of the real photo's pooled RGB histogram at 960x540 (as the scorer
resizes it). The translator uses the median over the public scenes, leaving out the scene being translated.
usage: build_tone.py <data dir> <out json>"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

data, out = Path(sys.argv[1]), Path(sys.argv[2])
stems = [f'sample_{i:05d}' for i in range(30)]
qs = []
for s in stems:
    sim = Image.open(data / 'images' / f'{s}_sim.png')
    real = np.asarray(Image.open(data / 'real' / f'{s}_real.jpg').convert('RGB').resize(sim.size, Image.Resampling.BILINEAR))
    h = np.histogram(real, bins=256, range=(0, 256))[0].astype(float)
    c = np.cumsum(h / h.sum())
    u = (np.arange(1024) + .5) / 1024
    qs.append([int(v) for v in np.searchsorted(c, u).clip(0, 255)])
out.write_text(json.dumps({'stems': stems, 'q': qs}))
print('wrote', out, len(qs))
