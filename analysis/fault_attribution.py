"""Who is wrong (paper RQ3): fault attribution of differing features: generated answer g, real-photo answer r, label y.`nusage: ISU_ROOT=<root> python fault_attribution.py <run> ...  (reads <root>/runs/<run>/report_nosam.json)"""
import collections, json, os, sys
ROOT = os.environ.get('ISU_ROOT', '.')
R = os.path.join(ROOT, 'runs') + '/'
for run in sys.argv[1:]:
    f = json.load(open(R + run + '/report_nosam.json'))['failure_raw']
    cat = collections.Counter()
    byfeat = collections.defaultdict(collections.Counter)
    scen = collections.Counter()
    for e in f['images']:
        lab = json.load(open(os.path.join(ROOT, 'data', 'labels') + '/' + e['image'] + '.json'))
        y = {k: ('UNKNOWN' if v is None else v) for k, v in lab.items()}
        g, r = e['prediction'], e['real_prediction']
        kinds = set()
        for k in g:
            if str(g[k]) == str(r.get(k)):
                continue
            yy = str(y.get(k))
            if str(g[k]) != yy and str(r.get(k)) == yy:
                c = 'gen_wrong_real_right'
            elif str(g[k]) == yy:
                c = 'gen_right_real_wrong'
            else:
                c = 'both_wrong'
            cat[c] += 1
            byfeat[k][c] += 1
            kinds.add(c)
        if e['failure']:
            scen['fail'] += 1
            if 'gen_wrong_real_right' in kinds:
                scen['fail_with_gen_error'] += 1
            if kinds == {'gen_right_real_wrong'}:
                scen['fail_only_real_wrong'] += 1
    print(run, f['failures'], dict(cat), dict(scen))
    for k, c in sorted(byfeat.items(), key=lambda kv: -sum(kv[1].values())):
        print('   ', k.ljust(32), dict(c))
