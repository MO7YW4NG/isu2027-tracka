"""Translate and evaluate translator variants on the 30 public scenes (paper Table II).

For each variant in a variants file: copy its base folder (relative to the repository root), change ta_params.json,
translate the public scenes with the official translate_cli.py, evaluate with the official Track A evaluator without
the SAM step (realism, and failures with Qwen2.5-VL-3B), average the Inception Score over random splits, and write
<results>/<variant>/{summary.json, report.json, generation_times.json, picks.jsonl}. A variant whose summary.json
exists is skipped, so a stopped job restarts with the same command.

Variant spec: "base" (folder, default translator), "set" (ta_params.json keys to replace), "drop" (regular expressions;
matching candidates are removed from the search stages).

usage: python eval/run_variants.py analysis/variants.json --results runs/ablation [--names a,b] [--keep-images]
"""
import argparse
import json
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STARTER = ROOT / 'starterkit_track_a'
DATA = ROOT / 'data'


def variant_folder(work: Path, name: str, spec: dict) -> Path:
    src = ROOT / spec.get('base', 'translator')
    dst = work / f'sub_{name}'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = json.loads((dst / 'ta_params.json').read_text())
    for k, v in spec.get('set', {}).items():
        p[k] = v
    drop = [re.compile(rx) for rx in spec.get('drop', [])]
    if drop and p.get('stages'):
        stages = [[n for n in st if not any(rx.search(n) for rx in drop)] for st in p['stages']]
        p['stages'] = [st for st in stages if st]
    (dst / 'ta_params.json').write_text(json.dumps(p))
    return dst


EVAL = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, '.')
from evaluator_cli import EvaluatorTrackA, TrackADataLoader
from track_a_metrics import load_labels
run, data = Path(sys.argv[1]), Path(sys.argv[2])
folders = TrackADataLoader().load(run, data)
assert TrackADataLoader().validate(folders), run
rep = {'contestant': run.name, 'sam': {}}
rep['realism_raw'] = EvaluatorTrackA.evaluate_realism(folders)
rep['failure_raw'] = EvaluatorTrackA.evaluate_failures(folders, 'qwen', 'cuda')
rep['final'] = EvaluatorTrackA.build_report(rep, load_labels(folders['labels']))
(run / 'report.json').write_text(json.dumps(rep, indent=1, default=str))
'''


def inception_mc(gen: Path, n_perm: int = 2000) -> dict:
    """Inception Score as the evaluator computes it (torchmetrics, 10 splits of 30 images after a random
    permutation), averaged over many permutations: the official value depends on the evaluator's RNG state."""
    import numpy as np
    import torch
    from PIL import Image
    from torchmetrics.image.inception import InceptionScore
    m = InceptionScore(splits=10, normalize=False).to('cuda')
    paths = sorted(gen.glob('*.png'))
    imgs = [torch.from_numpy(np.asarray(Image.open(p).convert('RGB').resize((299, 299), Image.Resampling.BILINEAR)).copy())
            .permute(2, 0, 1) for p in paths]
    for i in range(0, len(imgs), 16):
        m.update(torch.stack(imgs[i:i + 16]).to('cuda'))
    logits = torch.cat(m.features).double().cpu()
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(n_perm):
        f = logits[torch.from_numpy(rng.permutation(len(paths)))]
        p, lp = torch.softmax(f, 1), torch.log_softmax(f, 1)
        s = [(pp * (ll - pp.mean(0, keepdim=True).log())).sum(1).mean().exp() for pp, ll in zip(p.chunk(10), lp.chunk(10))]
        vals.append(float(torch.stack(s).mean()))
    del m
    torch.cuda.empty_cache()
    return {'is_mc_mean': float(np.mean(vals)), 'is_mc_sd': float(np.std(vals))}


def failures(rep: dict) -> dict:
    """Scene and feature failures by the official rule (the SUT answers a feature wrong on the generated image and
    right on the real photo), and which scenes do not fail."""
    sys.path.insert(0, str(STARTER))
    from track_a_metrics import public_features
    norm = lambda v: None if v is None else str(v).strip().upper()
    lv = lambda v: ('YES' if v else 'NO') if isinstance(v, bool) else norm(v)
    scenes = feats = testable = 0
    missed, per_scene = [], {}
    for e in rep['failure_raw']['images']:
        label = json.loads((DATA / 'labels' / f"{e['image']}.json").read_text())
        truth = {k: lv(x) for k, x in public_features(label).items()}
        gp, rp = e['generated_prediction'], e['real_prediction']
        fail = {k: norm(gp.get(k)) != truth[k] for k in truth if norm(rp.get(k)) == truth[k]}
        testable += len(fail)
        scenes += any(fail.values())
        feats += sum(fail.values())
        per_scene[e['image']] = sorted(k for k, v in fail.items() if v)
        if not any(fail.values()):
            missed.append(e['image'][-2:])
    return {'fails': scenes, 'fail_features': feats, 'testable_features': testable, 'missed': missed,
            'failing_by_scene': per_scene}


def run_variant(work: Path, results: Path, name: str, spec: dict, env: dict, keep_images: bool) -> None:
    out = results / name
    if (out / 'summary.json').exists():
        print(f'== {name}: done before, skipped', flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    folder = variant_folder(work, name, spec)
    run = work / f'run_{name}'
    if run.exists():
        shutil.rmtree(run)
    picks = out / 'picks.jsonl'
    picks.unlink(missing_ok=True)
    t0 = time.time()
    with open(out / 'translate.log', 'w') as log:
        r = subprocess.run([sys.executable, 'translate_cli.py', '--translator-dir', str(folder),
                            '--data-dir', str(DATA), '--output', str(run)],
                           cwd=STARTER, env=dict(env, TA_LOG=str(picks)), stdout=log, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f'{name}: translation failed, see {out / "translate.log"}')
    with open(out / 'eval.log', 'w') as log:
        r = subprocess.run([sys.executable, '-c', EVAL, str(run), str(DATA)],
                           cwd=STARTER, env=env, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f'{name}: evaluation failed, see {out / "eval.log"}')
    rep = json.loads((run / 'report.json').read_text())
    times = json.loads((run / 'generation_times.json').read_text())
    g = rep['realism_raw']['generated_vs_real']
    realism = {k: v for k, v in dict(g.get('distribution', {}), **g['summary']).items() if isinstance(v, (int, float))}
    summary = {'name': name, 'spec': spec, 'realism': realism, 'seconds_per_scene': times['total_seconds'] / times['scenes'],
               'total_seconds': times['total_seconds'], 'wall_seconds': round(time.time() - t0, 1)}
    summary.update(inception_mc(run / 'generated'))
    summary.update(failures(rep))
    import torch
    import transformers
    summary['env'] = {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
                      'transformers': transformers.__version__, 'python': platform.python_version()}
    for f in ('report.json', 'generation_times.json'):
        shutil.copy(run / f, out / f)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(f"== {name}: fails {summary['fails']} feats {summary['fail_features']} missed {summary['missed']} "
          f"s/scene {summary['seconds_per_scene']:.1f} IS {summary['is_mc_mean']:.4f} "
          f"SSIM {realism.get('ssim', float('nan')):.4f}", flush=True)
    if keep_images:   # generated images for eval/robust_eval.py
        shutil.copytree(run / 'generated', out / 'generated', dirs_exist_ok=True)
    shutil.rmtree(run, ignore_errors=True)
    shutil.rmtree(folder, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('variants', type=Path)
    ap.add_argument('--results', type=Path, required=True)
    ap.add_argument('--work', type=Path, default=Path('runs/work'))
    ap.add_argument('--names', default='')
    ap.add_argument('--keep-images', action='store_true')
    a = ap.parse_args()
    allv = json.loads(a.variants.read_text())
    names = [n for n in a.names.split(',') if n] or list(allv)
    work, results = a.work.resolve(), a.results.resolve()
    work.mkdir(parents=True, exist_ok=True)
    env = dict(__import__('os').environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    print(f'start {time.strftime("%H:%M:%S")}: {names}', flush=True)
    for n in names:
        run_variant(work, results, n, allv[n], env, a.keep_images)
    print(f'ALL_DONE {time.strftime("%H:%M:%S")}', flush=True)


if __name__ == '__main__':
    main()
