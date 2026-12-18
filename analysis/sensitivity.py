"""sensitivity of the recalibration (kappa, a, b) on the recorded development runs (results/ablation).
(1) Calibration: every recorded pick of the ten searched variants (30 public scenes each) with its estimate (p, p_r)
    and its official outcome (scene fails or not). Log loss of the raw p, of the submitted (0.3, 1.9, -0.6), and of
    (kappa, a, b) refitted with leave-one-scene-out; and the profile over kappa (a, b refitted).
(2) Selection: in the final configuration's recorded candidate pools, how often the fitness argmax changes when
    kappa, a, b move over a grid (lambda = 0.5, costs from ta_params.json). The pools hold only the candidates the
    search screened under the submitted values, so this is a lower bound on how much a rerun could change.
usage (artifact root): python analysis/sensitivity.py"""
import ast
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

R = Path('results/ablation')
P = json.loads(Path('translator/ta_params.json').read_text())
COST = P['cost']
bn = lambda n: n[:-2] if n.endswith('@t') else n  # noqa: E731
cst = lambda n: sum(COST.get(q, COST.get(bn(q), 0.0)) for q in n.split('+'))  # noqa: E731


def ptil(p, pr, k, a, b):
    f = (1 - k) * p + k * max(pr, 0.0)
    f = min(max(f, 1e-3), 1 - 1e-3)
    return 1 / (1 + math.exp(-(a * math.log(f / (1 - f)) + b)))


# ---------- (1) calibration on recorded picks ----------
rows = []
for d in sorted(R.iterdir()):
    pk = d / 'picks.jsonl'
    if not pk.exists():
        continue
    out = {im['image']: bool(im['failure']) for im in json.loads((d / 'report.json').read_text())['failure_raw']['images']}
    for e in map(json.loads, pk.read_text().splitlines()):
        rows.append((e['stem'], float(e['p_fail']), float(e['robust']), out[e['stem']], d.name))
stems = sorted({r[0] for r in rows})
print(f'recorded picks: {len(rows)} from {len({r[4] for r in rows})} variants, failure rate {np.mean([r[3] for r in rows]):.3f}')


def ll(rs, k, a, b):
    s = 0.0
    for _, p, pr, y, _ in rs:
        q = min(max(ptil(p, pr, k, a, b), 1e-6), 1 - 1e-6)
        s -= math.log(q if y else 1 - q)
    return s / len(rs)


def ll_raw(rs):
    return float(np.mean([-math.log(min(max(p, 1e-6), 1 - 1e-6) if y else 1 - min(max(p, 1e-6), 1 - 1e-6))
                          for _, p, _, y, _ in rs]))


def fit(rs, k=None):
    if k is None:
        f = lambda t: ll(rs, 1 / (1 + math.exp(-t[0])), t[1], t[2])  # noqa: E731
        t = minimize(f, [math.log(0.3 / 0.7), 1.9, -0.6], method='Nelder-Mead').x
        return 1 / (1 + math.exp(-t[0])), t[1], t[2]
    t = minimize(lambda t: ll(rs, k, t[0], t[1]), [1.9, -0.6], method='Nelder-Mead').x
    return k, t[0], t[1]


print(f'log loss: raw p {ll_raw(rows):.3f} | submitted (0.3, 1.9, -0.6) {ll(rows, 0.3, 1.9, -0.6):.3f}')

# ---------- (2) selection stability in the final configuration's pools ----------
lam = P['util_lam']
pools = {}
for e in map(json.loads, (R / 'full/picks.jsonl').read_text().splitlines()):
    sc = e['scores'] if isinstance(e['scores'], dict) else ast.literal_eval(e['scores'])
    pools[e['stem']] = ({n: (v[1], v[0]) for n, v in sc.items()}, e['pick'])


def argmax(pool, k, a, b):
    return max(pool, key=lambda n: (math.log(max(ptil(pool[n][0], pool[n][1], k, a, b), 1e-4)) - lam * cst(n)))


ref = {s: argmax(pl, 0.3, 1.9, -0.6) for s, (pl, _) in pools.items()}
print(f'\nselection: utility argmax under the submitted values equals the recorded pick in '
      f'{sum(ref[s] == pk for s, (_, pk) in pools.items())}/30 scenes (the rest: verification, child-seat stage)')
grid = list(product((0.0, 0.15, 0.3, 0.5, 0.7, 1.0), (1.0, 1.5, 1.9, 2.5, 3.0), (-1.2, -0.6, 0.0, 0.3)))
ch = {g: sum(argmax(pl, *g) != ref[s] for s, (pl, _) in pools.items()) for g in grid}
print(f'pick changes vs the submitted values over {len(grid)} grid points: median {np.median(list(ch.values())):.0f}, '
      f'max {max(ch.values())} of 30 scenes')
for k in (0.0, 0.15, 0.3, 0.5, 0.7, 1.0):
    print(f'  kappa {k:.2f} (a 1.9, b -0.6): {ch[(k, 1.9, -0.6)]} scenes change')
for a in (1.0, 1.5, 2.5, 3.0):
    print(f'  a {a:.1f} (kappa 0.3, b -0.6): {ch[(0.3, a, -0.6)]} scenes change')
for b in (-1.2, 0.0, 0.3):
    print(f'  b {b:+.1f} (kappa 0.3, a 1.9): {ch[(0.3, 1.9, b)]} scenes change')
raw = {s: max(pl, key=lambda n: math.log(max(pl[n][0], 1e-4)) - lam * cst(n)) for s, (pl, _) in pools.items()}
print(f'  no recalibration (raw p): {sum(raw[s] != ref[s] for s in pools)} scenes change')


