"""Contact sheets for the validity check (paper, Section IV, Data): for each public scene whose failure rests only on present objects, re-render the final
configuration's pick (as analysis/sam.py does, no SUT), check it against the recorded MSE, and save
render | output | real photo side by side with the failing features as a caption, one PNG per scene.
Run from the artifact root: python analysis/validity_sheets.py <out dir> stem [stem ...]"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path(sys.argv[1])
STEMS = sys.argv[2:]
R, DATA = Path('results'), Path('data')
sys.path.insert(0, str(Path('translator').resolve()))
import translator as T  # noqa: E402

rep = json.loads((R / 'ablation/full/report.json').read_text())
mse_rec = {im['image']: im['metrics']['mse'] for im in rep['realism_raw']['generated_vs_real']['images']}
fail = {im['image']: im for im in rep['failure_raw']['images']}
picks = {e['stem']: e['pick'] for e in map(json.loads, (R / 'ablation/full/picks.jsonl').read_text().splitlines())}
tr = T.Translator('none')
OUT.mkdir(parents=True, exist_ok=True)
try:
    font = ImageFont.truetype('arial.ttf', 22)
except OSError:
    font = ImageFont.load_default()
for stem in STEMS:
    sim = Image.open(DATA / 'images' / f'{stem}_sim.png').convert('RGB')
    label = json.loads((DATA / 'labels' / f'{stem}.json').read_text())
    real = Image.open(DATA / 'real' / f'{stem}_real.jpg').convert('RGB').resize(sim.size, Image.Resampling.BILINEAR)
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
    out = tr.finished(B, stem) if picks[stem] == 'base' else tr.render(picks[stem], B, sc, shirt, stem)
    m = float(((np.asarray(out, np.float64) - np.asarray(real, np.float64)) ** 2).mean())
    ok = abs(m - mse_rec[stem]) <= 1e-4 * mse_rec[stem]
    im = fail[stem]
    exp, gen, rp = im['expected'], im['prediction'], im['real_prediction']
    fl = [f'{k}: label {exp[k]}, output {gen.get(k)}, photo {rp.get(k)}' for k in exp
          if gen.get(k) != exp[k] and rp.get(k) == exp[k]]
    w, h = sim.size
    sheet = Image.new('RGB', (3 * w, h + 40 + 28 * len(fl)), 'white')
    for i, (t, p) in enumerate((('render', sim), (f'output ({picks[stem]})', out), ('real photo', real))):
        sheet.paste(p, (i * w, 40))
        ImageDraw.Draw(sheet).text((i * w + 8, 8), t, fill='black', font=font)
    for j, t in enumerate(fl):
        ImageDraw.Draw(sheet).text((8, h + 46 + 28 * j), t, fill='black', font=font)
    sheet.save(OUT / f'{stem}.png')
    out.save(OUT / f'{stem}_output.png')
    print(stem, picks[stem], 'MSE ok' if ok else f'MSE MISMATCH {m:.2f} vs {mse_rec[stem]:.2f}', fl, flush=True)
