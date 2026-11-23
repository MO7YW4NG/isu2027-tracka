"""Cross-hardware check of the real-photo-free selection loop.

A "world" is one numeric setup of the system under test (GPU x dtype x attention kernel) with
answers for every candidate image AND for the real photos, so the in-loop search sees that world's
generated-image answers and is scored against that world's real-photo answers (as in the official
run, where translator and evaluator share the machine).
The prior over Qwen(real) answers is the per-context answer distribution averaged over the chosen
worlds (each world weighs 1, so the effective sample size stays the number of scenes); the scene
under test is always left out (LOO), and --lwo also drops the test world itself from the prior.

usage: ana_xhw.py --worlds 3090,5090,5090e,5090f --prior 3090,5090 [--lwo] [--tau .98]
                  [--order a,b,...|--order-file f] [--max-calls 40] [--greedy] [--dump-prior out.json]
"""
import argparse, collections, json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image

P = Path(os.environ.get('ISU_ROOT', '.'))
sys.path.insert(0, str(P / 'track_a'))
from track_a_metrics import public_features  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--worlds', default='3090,5090')
ap.add_argument('--prior', default='3090')
ap.add_argument('--lwo', action='store_true')
ap.add_argument('--tau', type=float, default=0.98)
ap.add_argument('--order')
ap.add_argument('--order-file')
ap.add_argument('--max-calls', type=int, default=40)
ap.add_argument('--greedy', action='store_true', help='derive the order greedily (prior-predicted solves)')
ap.add_argument('--dump-prior')
ap.add_argument('--frag', action='store_true', help='hardware-fragility floor from the prior worlds')
ap.add_argument('--agree', help='worlds for the conditional-agreement model (default: marginal model)')
args = ap.parse_args()
STEMS = [f'sample_{i:05d}' for i in range(30)]
STRONG = ['night', 'blur4', 'fog', 'jpeg10', 'lowres4', 'motion15', 'overexp', 'nir', 'tungsten', 'coolstrong']
EXCLUDE = {'belt_dark', 'obj_sup', 'sim', 'sd30lut'}


def load_pool_world(files):
    gen, real = {}, None
    for f in files:
        d = json.loads(Path(f).read_text())
        r = d.pop('_real')
        real = real or r
        for s, v in d.items():
            gen.setdefault(s, {}).update(v)
    return gen, real


def load_robust_world(cfg):
    path = P / 'ta_runs' / 'robust' / f'{cfg}.json'
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    gen, real = {}, {}
    for k, v in d.items():
        p = Path(k)
        if p.parent.name == 'real':
            real[p.name[:-len('_real.jpg')]] = v
        elif p.parent.name == 'generated' and p.parent.parent.name == 'lut_rgb_deg':
            gen.setdefault(p.stem, {})['base'] = v
        elif p.parent.parent.name == 'pool':
            gen.setdefault(p.stem, {})[p.parent.name] = v
    return gen, real


WORLDS = {}
WORLDS['3090'] = load_pool_world(sorted((P / 'ta_runs' / 'pool').glob('answers*.json')))
WORLDS['5090'] = load_pool_world([P / 'ta_runs' / 'pool_5090' / 'answers.json'])
for tag, cfg in (('5090e', 'bf16-eager'), ('5090f', 'fp32-sdpa'), ('5090h', 'fp16-sdpa')):
    w = load_robust_world(cfg)
    if w and len(w[1]) == 30:
        WORLDS[tag] = w
print('worlds available:', {k: (sum(len(v) for v in g.values()), len(r)) for k, (g, r) in WORLDS.items()})

labels = {s: json.loads((P / 'data' / 'labels' / f'{s}.json').read_text()) for s in STEMS}
CM = {c['name']: c['color_rgb'] for c in json.loads((P / 'data' / 'instance_seg' / 'instance_seg_class_map.json').read_text())}
N = lambda v: None if v is None else str(v).strip().upper()


def pose(s):
    seg = np.asarray(Image.open(P / 'data' / 'instance_seg' / f'{s}_instance_seg.png').convert('RGB'))
    m = np.all(seg == np.array(CM['driver_phone']), -1)
    return 'none' if not m.any() else ('ear' if np.nonzero(m)[0].mean() / m.shape[0] < 0.7 else 'lap')


POSE = {s: pose(s) for s in STEMS}
lab = lambda s, k: 'UNKNOWN' if (k == 'baby' and labels[s].get(k) is None) else N(labels[s].get(k))


def keys(s, k):
    ks = [f'{k}={lab(s, k)}']
    if k == 'driver_phone' and lab(s, k) == 'YES':
        ks.insert(0, f'{k}={lab(s, k)}|{POSE[s]}')
    if k == 'driver_safety_belt' and lab(s, k) == 'YES':
        ks.insert(0, f'{k}={lab(s, k)}|{labels[s].get("driver_tshirt_color")}')
    return ks


def build_prior(worlds):
    """ctx: key -> answer -> averaged count; by_stem: stem -> [[key, answer, weight], ...]"""
    ctx = collections.defaultdict(lambda: collections.defaultdict(float))
    by_stem = collections.defaultdict(list)
    w = 1.0 / len(worlds)
    for name in worlds:
        real = WORLDS[name][1]
        for s in STEMS:
            for k in public_features(labels[s]):
                a = str(N(real[s].get(k)))
                for key in keys(s, k):
                    ctx[key][a] += w
                    by_stem[s].append([key, a, w])
    return ctx, by_stem


def build_frag(worlds):
    """Hardware fragility: key -> [scenes whose real-photo answer is not unanimous across the worlds, scenes]."""
    st = collections.defaultdict(lambda: [0.0, 0.0])
    by_stem = collections.defaultdict(list)
    if len(worlds) < 2:
        return st, by_stem
    for s in STEMS:
        for k in public_features(labels[s]):
            flip = float(len({str(N(WORLDS[w][1][s].get(k))) for w in worlds}) > 1)
            for key in keys(s, k):
                st[key][0] += flip
                st[key][1] += 1
                by_stem[s].append([key, flip])
    return st, by_stem


def frag_loo(frag, s):
    st, by_stem = frag
    t = {k: list(v) for k, v in st.items()}
    for key, flip in by_stem[s]:
        t[key][0] -= flip
        t[key][1] -= 1
    return t


def phi(tf, s, k, min_support=3):
    f, n = 0.0, 0.0
    for key in keys(s, k):
        f, n = tf.get(key, [0.0, 0.0])
        if n >= min_support - 1e-9:
            break
    return f / (n + 1) if n > 0 else 0.0


def table_loo(prior, s):
    ctx, by_stem = prior
    t = {k: dict(v) for k, v in ctx.items()}
    for key, a, w in by_stem[s]:
        t[key][a] -= w
    return t


def p_fail(t, s, pred, alpha=0.5, min_support=3, tf=None):
    pm = 1.0
    for k in public_features(labels[s]):
        cnt = {}
        for key in keys(s, k):
            cnt = t.get(key, {})
            if sum(cnt.values()) >= min_support - 1e-9:
                break
        q = (cnt.get(str(N(pred.get(k))), 0) + alpha / 4) / (sum(cnt.values()) + alpha)
        if tf is not None:
            q = 1 - (1 - q) * (1 - phi(tf, s, k))
        pm *= q
    return 1 - pm


def build_agree(worlds):
    """Conditional agreement: key -> gen answer a -> [support, agree], where every (scene, world, distinct
    generated answer a among that scene's candidates) adds weight 1/len(worlds), and agree counts the
    cases where the real-photo answer (same world) equals a. Captures that generated and real answers
    for the same scene are correlated (both look at the same objects)."""
    st = collections.defaultdict(lambda: collections.defaultdict(lambda: [0.0, 0.0]))
    by_stem = collections.defaultdict(list)
    w = 1.0 / len(worlds)
    for name in worlds:
        gen, real = WORLDS[name]
        for s in STEMS:
            cands = [v for c, v in gen.get(s, {}).items() if c not in EXCLUDE and v]
            for k in public_features(labels[s]):
                r = str(N(real[s].get(k)))
                for a in {str(N(v.get(k))) for v in cands}:
                    ag = w * (a == r)
                    for key in keys(s, k):
                        st[key][a][0] += w
                        st[key][a][1] += ag
                        by_stem[s].append([key, a, w, ag])
    return st, by_stem


def agree_loo(agree, s):
    st, by_stem = agree
    t = {k: {a: list(v) for a, v in d.items()} for k, d in st.items()}
    for key, a, w, ag in by_stem[s]:
        t[key][a][0] -= w
        t[key][a][1] -= ag
    return t


def p_fail_agree(t, ta, s, pred, alpha=0.5, beta=1.0, min_support=3, tf=None):
    """1 - prod_f P(real_f = gen_f | context, gen_f): agreement rate shrunk towards the marginal."""
    pm = 1.0
    for k in public_features(labels[s]):
        a = str(N(pred.get(k)))
        cnt = {}
        for key in keys(s, k):
            cnt = t.get(key, {})
            if sum(cnt.values()) >= min_support - 1e-9:
                break
        m = (cnt.get(a, 0) + alpha / 4) / (sum(cnt.values()) + alpha)
        sup, ag = 0.0, 0.0
        for key in keys(s, k):
            sup, ag = ta.get(key, {}).get(a, [0.0, 0.0])
            if sup >= min_support - 1e-9:
                break
        q = (ag + beta * m) / (sup + beta)
        if tf is not None:
            q = 1 - (1 - q) * (1 - phi(tf, s, k))
        pm *= q
    return 1 - pm


def actual_fail(real, s, pred):
    return [k for k in public_features(labels[s]) if N(pred.get(k)) != N(real[s].get(k))]


def run(world, order, prior_worlds, tau, agree_worlds=None, frag=False):
    gen, real = WORLDS[world]
    t_all = build_prior(prior_worlds)
    a_all = build_agree(agree_worlds) if agree_worlds else None
    f_all = build_frag(prior_worlds) if frag else None
    fails, calls, picks, rows = 0, 0, collections.Counter(), {}
    for s in STEMS:
        t = table_loo(t_all, s)
        tf = frag_loo(f_all, s) if f_all else None
        if a_all:
            ta = agree_loo(a_all, s)
            score = lambda t_, s_, pred: p_fail_agree(t_, ta, s_, pred, tf=tf)
        else:
            score = lambda t_, s_, pred: p_fail(t_, s_, pred, tf=tf)
        best, bp, n = 'base', -1.0, 0
        for c in order:
            if n >= args.max_calls:
                break
            pred = gen.get(s, {}).get(c)
            if c not in gen.get(s, {}):
                continue  # not applicable to this scene (no such object) or not computed
            n += 1
            if not pred:
                continue
            pf = score(t, s, pred)
            if pf > bp + 1e-9:
                best, bp = c, pf
            if pf >= tau:
                break
        calls += n
        fl = actual_fail(real, s, gen[s][best]) if gen[s].get(best) else []
        fails += bool(fl)
        picks[best] += 1
        rows[s] = (best, round(bp, 4), fl, n)
    return fails, calls / len(STEMS), rows, picks


def greedy(prior_worlds, worlds, tau, agree_worlds=None, frag=False):
    """Append the candidate predicted (p_fail >= tau under the LOO prior) to solve the most still-unsolved
    scenes in every world; strong camera conditions only after the rest."""
    t_all = build_prior(prior_worlds)
    tabs = {s: table_loo(t_all, s) for s in STEMS}
    a_all = build_agree(agree_worlds) if agree_worlds else None
    atabs = {s: agree_loo(a_all, s) for s in STEMS} if a_all else None
    f_all = build_frag(prior_worlds) if frag else None
    ftabs = {s: frag_loo(f_all, s) for s in STEMS} if f_all else {s: None for s in STEMS}
    score = ((lambda s, p: p_fail_agree(tabs[s], atabs[s], s, p, tf=ftabs[s])) if a_all
             else (lambda s, p: p_fail(tabs[s], s, p, tf=ftabs[s])))
    cands = sorted(set().union(*(set().union(*(v.keys() for v in WORLDS[w][0].values())) for w in worlds)) - EXCLUDE)

    def solved(c):
        out = set()
        for s in STEMS:
            preds = [WORLDS[w][0][s][c] for w in worlds if c in WORLDS[w][0].get(s, {})]
            if preds and all(p and score(s, p) >= tau for p in preds):
                out.add(s)
        return out

    table = {c: solved(c) for c in cands}
    order, left = ['base'], set(STEMS) - table.get('base', set())
    for phase in ([c for c in cands if c not in STRONG and c != 'base'], [c for c in cands if c in STRONG]):
        pool = list(phase)
        while pool:
            c = max(pool, key=lambda c: (len(table[c] & left), len(table[c])))
            pool.remove(c)
            left -= table[c]
            order.append(c)
    print(f'greedy: predicted-unsolved in all worlds {sorted(s[-2:] for s in left)}')
    return order


worlds = [w for w in args.worlds.split(',') if w in WORLDS]
prior_names = [w for w in args.prior.split(',') if w in WORLDS]
if args.order_file:
    order = Path(args.order_file).read_text().strip().split(',')
elif args.order:
    order = args.order.split(',')
else:
    order = None
agree_names = [w for w in args.agree.split(',') if w in WORLDS] if args.agree else None
if args.greedy:
    order = greedy(prior_names, worlds, args.tau, agree_names, args.frag)
    print('ORDER', ','.join(order))
if args.dump_prior:
    ctx, by_stem = build_prior(prior_names)
    fr, fr_by = build_frag(prior_names)
    ag, ag_by = build_agree(agree_names) if agree_names else ({}, {})
    Path(args.dump_prior).write_text(json.dumps({'ctx': {k: dict(v) for k, v in sorted(ctx.items())},
                                                  'by_stem': dict(by_stem),
                                                  'frag': {k: v for k, v in sorted(fr.items())},
                                                  'frag_by_stem': dict(fr_by), 'worlds': prior_names,
                                                  **({'agree': {k: {a: v for a, v in d.items()} for k, d in sorted(ag.items())},
                                                      'agree_by_stem': dict(ag_by), 'agree_worlds': agree_names}
                                                     if agree_names else {})}))
    print('prior written', args.dump_prior)
for w in (worlds if order else []):
    pw = [x for x in prior_names if not (args.lwo and x == w)] or prior_names
    aw = ([x for x in agree_names if not (args.lwo and x == w)] or agree_names) if agree_names else None
    f, cps, rows, picks = run(w, order, pw, args.tau, aw, args.frag)
    miss = [(s[-2:], rows[s][0], rows[s][1]) for s in STEMS if not rows[s][2]]
    print(f'world {w:6s} prior={"+".join(pw):22s} agree={"+".join(aw or []):10s} tau={args.tau}: fail {f}/30  calls/scene {cps:.1f}  '
          f'miss={miss}  picks={dict(picks.most_common(6))}')
