"""Validity check (paper, Section IV, Data): which failing public scenes of the final configuration rest only on present objects.
A feature counts as failing (official rule) when the SUT answers it wrongly on the translation and correctly on the
real photo. A failing feature is 'absent' when its label is NO or UNKNOWN (the SUT reports something that is not
there, wrong whether or not the spot stays visible), else 'present' (the SUT misses or misjudges a labeled object,
which may be invalid if the edit made the object unrecognizable). Writes a CSV checklist for the human check.
usage: python analysis/validity_failures.py <results dir> <out.csv>"""
import csv
import json
import sys
from pathlib import Path

R = Path(sys.argv[1])
imgs = json.loads((R / 'ablation' / 'full' / 'report.json').read_text())['failure_raw']['images']
picks = {}
for ln in (R / 'ablation' / 'full' / 'picks.jsonl').read_text().splitlines():
    if ln.strip():
        d = json.loads(ln)
        picks[d.get('stem') or d.get('scene') or d.get('image')] = d
rows, n_fail, n_absent, only_present = [], 0, 0, []
for im in imgs:
    exp, real, gen = im['expected'], im['real_prediction'], im['prediction']
    fails = [k for k, y in exp.items() if gen.get(k) != y and real.get(k) == y]
    if not fails:
        continue
    n_fail += 1
    kinds = {k: ('absent' if exp[k] in ('NO', 'UNKNOWN') and str(gen.get(k)) not in ('NO', 'UNKNOWN', 'None') else ('obscure?' if exp[k] in ('NO', 'UNKNOWN') else 'present')) for k in fails}
    if 'absent' in kinds.values():
        n_absent += 1
    else:
        only_present.append(im)
    name = im.get('image') or im.get('name') or im.get('stem')
    for k in fails:
        rows.append({'scene': name, 'feature': k, 'label': exp[k], 'answer_on_output': gen.get(k),
                     'answer_on_photo': real.get(k), 'kind': kinds[k],
                     'scene_rests_only_on_present': 'absent' not in kinds.values(),
                     'object_recognizable_by_human (Y/N)': ''})
print(f'failing public scenes: {n_fail}; with an absent-object failure: {n_absent}; only present objects: '
      f'{len(only_present)}')
for im in only_present:
    exp, real, gen = im['expected'], im['real_prediction'], im['prediction']
    print(' ', im.get('image') or im.get('name'), [(k, exp[k], gen.get(k)) for k in exp
                                                    if gen.get(k) != exp[k] and real.get(k) == exp[k]])
print('picks keys sample:', list(picks)[:3])
with open(sys.argv[2], 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

