"""Paper ablation table (Table II): public 30 scenes, official evaluation without SAM. Each row removes one component of
the submitted translator (variants from analysis/ablation_variants.py, translated and evaluated into runs/<name>).
Prints failures, picks on the second base, mean seconds and the realism metrics.
usage: ISU_ROOT=<root> python analysis/ablation.py   (reads <root>/runs/<name>/report_nosam.json and picks.jsonl)"""
import json
import os
from pathlib import Path

R = Path(os.environ.get('ISU_ROOT', '.')) / 'runs'
ROWS = [('full system', 'mirage'), ('- exposure calibration', 'no_exposure_calibration'),
        ('- gain field', 'no_gain_field'), ('- mid-band shrink', 'no_midband'),
        ('- second base (@t)', 'no_second_base'), ('- composition stage', 'no_composition'),
        ('- two-group rule', 'one_group'), ('- no-gain strip', 'keep_idle_edits'),
        ('base appearance only', 'base_only')]
K = ['fid', 'kid_mean', 'inception_score_mean', 'ssim', 'psnr', 'correlation_coefficient', 'histogram_intersection',
     'lbp_histogram_similarity', 'glcm_texture_distance', 'vgg_perceptual_distance', 'fractal_dimension_similarity',
     'kl_divergence', 'wasserstein_distance']


def flat(d, out):
    for k, v in d.items():
        if isinstance(v, dict):
            flat(v, out)
        elif isinstance(v, (int, float)):
            out.setdefault(k.replace('realism_', ''), v)
    return out


print('%-22s %4s %3s %5s ' % ('row', 'fail', '@t', 's') + ' '.join('%8s' % k[:8] for k in K))
for name, run in ROWS:
    r = json.loads((R / run / 'report_nosam.json').read_text())
    m = flat(r['realism_raw'], {})
    f = r['failure_raw'].get('failures')
    L = [json.loads(x) for x in (R / run / 'picks.jsonl').read_text().splitlines() if x.strip()]
    nt = sum('@t' in x['pick'] for x in L)
    s = sum(x.get('seconds', 0) for x in L) / len(L)
    print('%-22s %4s %3d %5.2f ' % (name, f, nt, s) + ' '.join('%8.4g' % m.get(k, float('nan')) for k in K))
