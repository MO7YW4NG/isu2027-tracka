"""Table III (RQ3): per label class (NO, UNKNOWN, other), features scored on the public photos, correct on the photo,
and with MIRAGE (results/ablation/full) failing features and failing scenes with a failure in that class.
'other' is split by whether the SUT is correct on the camera-only translation (base_only), as analysis/rq3.py does.
Also: absent-object reports (label NO/UNKNOWN, answer asserts presence) per class. Run from the artifact root."""
import ast
import json
from collections import defaultdict
from pathlib import Path

R = Path('results/ablation')
P = lambda v: v if isinstance(v, dict) else ast.literal_eval(v)  # noqa: E731


def load(name):
    return {im['image']: im for im in json.loads((R / name / 'report.json').read_text())['failure_raw']['images']}


base, full, ident = load('base_only'), load('full'), None
idp = Path('results/identity_translator/report.json')
if idp.exists():
    ident = {im['image']: im for im in json.loads(idp.read_text())['failure_raw']['images']}

st = defaultdict(lambda: defaultdict(int))
scenes = defaultdict(set)
for s, im in base.items():
    exp, real, gen = P(im['expected']), P(im['real_prediction']), P(im['prediction'])
    ff = P(full[s]['feature_failures'])
    fpred = P(full[s]['prediction'])
    for k, y in exp.items():
        if y in ('NO', 'UNKNOWN'):
            c = y
        else:
            c = 'other, base ok' if gen.get(k) == y else 'other, base wrong'
        st[c]['n'] += 1
        st[c]['photo_ok'] += real.get(k) == y
        if ff.get(k):
            st[c]['fail'] += 1
            scenes[c].add(s)
            if y in ('NO', 'UNKNOWN') and fpred.get(k) not in ('NO', 'UNKNOWN', None, ''):
                st[c]['presence'] += 1
                scenes[c + ' presence'].add(s)
print(f"{'class':20s} {'n':>4s} {'photo ok':>9s} {'fail feat':>9s} {'presence':>9s} {'scenes':>7s} {'pres. scenes':>12s}")
for c in ('NO', 'UNKNOWN', 'other, base ok', 'other, base wrong'):
    d = st[c]
    print(f"{c:20s} {d['n']:4d} {d['photo_ok']:9d} {d['fail']:9d} {d['presence']:9d} {len(scenes[c]):7d} "
          f"{len(scenes[c + ' presence']):12d}")
print('failing scenes (full):', sum(im['failure'] in (True, 'True') for im in full.values()))
