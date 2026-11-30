"""lcorr.json for the fine luma correction (camera step 5): mean luma of each 12-pixel cell (80 x 45 cells at 960 x 540)
of the 30 public photos, resized to 960 x 540 as the evaluator does. The translator averages the photos' grids with the
scene's own photo left out and moves each cell of the image a fraction of the way toward that mean ('lcorrC').

'out' holds the same grid for base outputs. Only the multiplicative variant 'lcorrA' reads it, and the submitted
configuration does not use that variant. Pass a folder of base outputs (sample_xxxxx.png) to recompute it. Without one,
'out' is kept from the existing destination file, or set equal to 'real' if there is none.

usage: python stats/build_lcorr.py data translator/lcorr.json [base_output_dir]"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

C = 12


def cells(img):
    g = np.asarray(img.convert('L'), np.float64)
    h, w = g.shape
    return g[:h // C * C, :w // C * C].reshape(h // C, C, w // C, C).mean((1, 3))


data, dst = Path(sys.argv[1]), Path(sys.argv[2])
base = Path(sys.argv[3]) if len(sys.argv) > 3 else None
stems = [f'sample_{i:05d}' for i in range(30)]
real = [cells(Image.open(data / 'real' / f'{s}_real.jpg').convert('RGB')
              .resize((960, 540), Image.Resampling.BILINEAR)).round(2).tolist() for s in stems]
if base is not None:
    out = [cells(Image.open(base / f'{s}.png')).round(2).tolist() for s in stems]
elif dst.exists():
    out = json.loads(dst.read_text())['out']
else:
    out = real
with open(dst, 'w') as f:
    json.dump({'cell': C, 'stems': stems, 'real': real, 'out': out}, f)
print(dst, 'grid', np.array(real).shape)
