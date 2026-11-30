"""RQ3: which features the SUT reads correctly on the public photos. Counts, over the features the official check
scores, how many the SUT answers correctly on the real photo, split into features labeled NO or UNKNOWN (mostly absent
objects) and the others. For the others it splits again by whether the SUT is also correct on the unedited translation
(the base appearance, runs/ablation/base_only), and counts photos on which it reads none of the others correctly.
usage: python analysis/rq3.py [runs dir]"""
import json
import sys
from pathlib import Path

R = Path(sys.argv[1] if len(sys.argv) > 1 else 'runs')
imgs = json.loads((R / 'ablation' / 'base_only' / 'report.json').read_text())['failure_raw']['images']
neg, pos, tr_ok, tr_bad = [0, 0], [0, 0], [0, 0], [0, 0]
none_present = photos_present = 0
for im in imgs:
    exp, real, gen = im['expected'], im['real_prediction'], im['prediction']
    present_ok = []
    for k, y in exp.items():
        ok = real.get(k) == y
        if y in ('NO', 'UNKNOWN'):
            neg[0] += ok
            neg[1] += 1
            continue
        pos[0] += ok
        pos[1] += 1
        present_ok.append(ok)
        t = tr_ok if gen.get(k) == y else tr_bad
        t[0] += ok
        t[1] += 1
    if present_ok:
        photos_present += 1
        none_present += not any(present_ok)
print(f'labeled NO/UNKNOWN: read correctly on the photo {neg[0]}/{neg[1]}')
print(f'others: read correctly on the photo {pos[0]}/{pos[1]}')
print(f'  of these, correct on the unedited translation too: {tr_ok[0]}/{tr_ok[1]}; otherwise {tr_bad[0]}/{tr_bad[1]}')
print(f'photos on which none of the others is read correctly: {none_present}/{photos_present}')
