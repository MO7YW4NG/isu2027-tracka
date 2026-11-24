"""Who is wrong (paper RQ3): fault attribution of the differing features, over the features the official oracle compares
(report 'feature_matches'): generated answer g, real-photo answer r, label y. An omitted answer counts as its own value,
so it is always wrong; a null label counts as UNKNOWN, as the oracle does for 'baby'.
usage: ISU_ROOT=<root> python fault_attribution.py <run> ...  (reads <root>/runs/<run>/report_nosam.json)"""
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
        g, r = e['generated_prediction'], e['real_prediction']
        kinds = set()
        for k, same in e['feature_matches'].items():
            if same:
                continue
            gv, rv, yy = str(g.get(k, '<omitted>')), str(r.get(k, '<omitted>')), str(lab.get(k) if lab.get(k) is not None else 'UNKNOWN')
            if gv != yy and rv == yy:
                c = 'gen_wrong_real_right'
            elif gv == yy:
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
