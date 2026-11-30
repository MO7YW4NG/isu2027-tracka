"""Paper ablation table (Table II) from runs/ablation/<variant>/ (eval/run_variants.py) and runs/robust/<setup>.json
(eval/robust_eval.py). Prints failing scenes and features under the official setup (bf16, SDPA), failing scenes under
the three other setups, seconds per scene and realism metrics, plus picks on the second base and the Inception Score.
usage: python analysis/ablation.py [runs dir]"""
import json
import sys
from pathlib import Path

R = Path(sys.argv[1] if len(sys.argv) > 1 else 'runs')
ROWS = [('full system', 'full'), ('- luma correction', 'no_lcorr'), ('- exposure calibration', 'no_expcal'),
        ('- gain field', 'no_gain'), ('- mid-band shrink', 'no_mid'), ('- second base', 'no_second_base'),
        ('- composition', 'no_compose'), ('- child-seat stage', 'no_fallback'), ('- utility', 'no_utility'),
        ('- recalibration', 'no_recal'), ('base appearance only', 'base_only'), ('identity translator', 'identity')]
SETUPS = ['fp32-sdpa', 'bf16-eagerllm', 'fp16-sdpa']
rob = {k: json.loads((R / 'robust' / f'{k}.json').read_text()) if (R / 'robust' / f'{k}.json').exists() else {}
       for k in SETUPS}

print(f"{'configuration':23s} fail feat {'robust':10s}    s   SSIM  Corr    KL    FID   KID   Hist    IS  2nd")
for label, run in ROWS:
    d = R / 'ablation' / run
    if not (d / 'summary.json').exists():
        print(f'{label:23s} (not run)')
        continue
    s = json.loads((d / 'summary.json').read_text())
    m = s['realism']
    picks = [json.loads(x) for x in (d / 'picks.jsonl').read_text().splitlines() if x.strip()] \
        if (d / 'picks.jsonl').exists() else []
    second = sum('@t' in p['pick'] for p in picks)
    robust = ','.join(str(rob[k].get(run, {}).get('failures', '-')) for k in SETUPS)
    print(f"{label:23s} {s['fails']:4d} {s['fail_features']:4d} {robust:10s} {s['seconds_per_scene']:5.1f} "
          f"{m['ssim']:.3f} {m['correlation_coefficient']:.3f} {m['kl_divergence']:.3f} {m['fid']:6.1f} "
          f"{m['kid_mean']:.3f} {m['histogram_intersection']:.3f} {s['is_mc_mean']:.3f} {second:4d}")
