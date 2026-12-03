"""SAM IoU against the render on the 30 public scenes (paper, RQ1), for the real photo, the base appearance and the
final configuration. It uses the official evaluator's structure check: the class-agnostic SAM partition
(TransformersSamSegmenter, facebook/sam-vit-base) of the render and of the other image, compared by matched IoU
(partition_metrics), with the render's partition resized to the other image's size as evaluate_validity does.

The two translations are re-rendered without the system under test: the base appearance is what the translator returns
when no SUT is loaded, and the final configuration's image is the candidate recorded in
<runs>/ablation/full/picks.jsonl, rendered as Translator.render does. Each image is checked against the per-image MSE
to the photo in the recorded report. The real photo is compared at the render's size and at its own.
usage: python analysis/sam.py [runs dir] [output json]      (default: runs, runs/sam.json)"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

R = Path(sys.argv[1] if len(sys.argv) > 1 else 'runs')
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else 'runs/sam.json')
DATA = Path('data')
sys.path.insert(0, str(Path('translator').resolve()))
sys.path.insert(0, str(Path('starterkit_track_a').resolve()))
import translator as T  # noqa: E402
from image_metrics_utils import TransformersSamSegmenter, partition_metrics, resize_labels  # noqa: E402


def recorded_mse(cfg):
    rep = json.loads((R / 'ablation' / cfg / 'report.json').read_text())
    return {im['image']: im['metrics']['mse'] for im in rep['realism_raw']['generated_vs_real']['images']}


def mse(gen, real):   # as the evaluator's paired metrics: the photo resized to the image
    real = real.resize(gen.size, Image.Resampling.BILINEAR)
    return float(((np.asarray(gen, np.float64) - np.asarray(real, np.float64)) ** 2).mean())


tr = T.Translator('none')
picks = {e['stem']: e['pick'] for e in map(json.loads, (R / 'ablation/full/picks.jsonl').read_text().splitlines())}
rec = {'base': recorded_mse('base_only'), 'full': recorded_mse('full')}
seg = TransformersSamSegmenter('facebook/sam-vit-base')
rows = []
for stem in sorted(picks):
    sim = Image.open(DATA / 'images' / f'{stem}_sim.png').convert('RGB')
    label = json.loads((DATA / 'labels' / f'{stem}.json').read_text())
    real = Image.open(DATA / 'real' / f'{stem}_real.jpg').convert('RGB')
    mask = Image.open(DATA / 'instance_seg' / f'{stem}_instance_seg.png').convert('RGB').resize(sim.size, Image.NEAREST)
    x = np.asarray(sim, np.float32)
    tr._e2 = tr.regime(label)
    sc = T.Scene(x, np.asarray(mask), tr.classes)
    if tr.ops and tr.tone_ops:
        B, tr._BT = tr.dual_base(x, stem, sc)
    else:
        B = tr.base(x, stem, sc)
        tr._BT = tr.base_ops(x, tr.tone_ops, stem, sc) if tr.tone_ops else B
    shirt = label.get('driver_tshirt_color') or 'BLACK'
    images = {
        'real_resized': real.resize(sim.size, Image.Resampling.BILINEAR),
        'real_native': real,
        'base': tr.finished(B, stem),
        'full': tr.finished(B, stem) if picks[stem] == 'base' else tr.render(picks[stem], B, sc, shirt, stem),
    }
    for k in ('base', 'full'):
        m, r = mse(images[k], real), rec[k][stem]
        if abs(m - r) > 1e-4 * r:
            print(f'  warning: {stem} {k} MSE {m:.2f} differs from the recorded {r:.2f}', flush=True)
    first = seg.predict(sim)
    row = {'image': stem, 'pick': picks[stem]}
    for k, im in images.items():
        row[k] = partition_metrics(resize_labels(first, im.size), resize_labels(seg.predict(im), im.size), -1)['matched_iou']
    rows.append(row)
    print(stem, ' '.join(f'{k} {row[k]:.3f}' for k in images), flush=True)

mean = {k: float(np.mean([r[k] for r in rows])) for k in ('real_resized', 'real_native', 'base', 'full')}
print('mean SAM IoU against the render:', ', '.join(f'{k} {v:.3f}' for k, v in mean.items()))
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({'mean': mean, 'images': rows}, indent=1))
