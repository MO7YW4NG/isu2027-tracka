"""Official Track A evaluation without the SAM structure step (slow, and structure is unchanged by
appearance-only edits): realism (public metrics), failure rate (Qwen2.5-VL-3B), feature diversity, efficiency,
using the evaluator's own functions. usage (from track_a/): eval_nosam.py <run dir> ... -> <run>/report_nosam.json"""
import json
import sys
from pathlib import Path

sys.path.insert(0, '.')
from evaluator_cli import EvaluatorTrackA, TrackADataLoader  # noqa: E402
from track_a_metrics import load_labels  # noqa: E402

for run in sys.argv[1:]:
    run = Path(run)
    folders = TrackADataLoader().load(run, Path('../data'))
    assert TrackADataLoader().validate(folders), run
    report = {'contestant': run.name, 'sam': {}}
    report['realism_raw'] = EvaluatorTrackA.evaluate_realism(folders)
    report['failure_raw'] = EvaluatorTrackA.evaluate_failures(folders, 'qwen', 'cuda')
    report['final'] = EvaluatorTrackA.build_report(report, load_labels(folders['labels']))
    (run / 'report_nosam.json').write_text(json.dumps(report, indent=1, default=str))
    f = report['final']
    print(run.name, 'failure', report['failure_raw'].get('failure_rate'),
          'diversity', (f.get('feature_diversity') or {}).get('mean_pairwise_hamming'), flush=True)
