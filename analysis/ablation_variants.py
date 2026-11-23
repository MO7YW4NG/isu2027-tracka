"""Translator variants for the paper's ablation (Table II): each removes one component of the submitted translator.
usage: python analysis/ablation_variants.py [out dir]   -> <out>/<variant>/ (copies of translator/ with changed
ta_params.json). Translate and evaluate each variant like translator/, then run analysis/ablation.py."""
import json
import shutil
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / 'translator'
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else 'runs/ablation_variants')
P = json.loads((SRC / 'ta_params.json').read_text(encoding='utf-8'))
ST = P['stages']
V = {
    'no_exposure_calibration': {'base_ops': ['lut', 'gain', 'win.3', 'mid0.7', 'tone', 'adablur0.7'], 'finish_e2': None},
    'no_gain_field': {'base_ops': [o for o in P['base_ops'] if o != 'gainr2']},
    'no_midband': {'base_ops': [o for o in P['base_ops'] if not o.startswith('midd')]},
    'no_second_base': {'stages': [[c for c in s if not c.endswith('@t')] for s in ST]},
    'no_composition': {'stages': [s for s in ST if s != ['compose']]},
    'one_group': {'min_groups': 1},
    'keep_idle_edits': {'strip_nogain': False},
    'base_only': {'stages': [['base']]},
}
for name, change in V.items():
    dst = OUT / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(SRC, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = dict(P)
    p.update(change)
    (dst / 'ta_params.json').write_text(json.dumps(p), encoding='utf-8')
    print(name, change)