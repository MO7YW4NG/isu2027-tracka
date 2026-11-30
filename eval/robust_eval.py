"""Numeric robustness of the failures (paper Table II, Robust): the official failure check (evaluate_failure_rate) with
the official Qwen2.5-VL-3B analyzer loaded in another numeric setup, as a proxy for running the check on other
hardware. Real-photo answers are cached per setup, so each further run costs its 30 images.

setup: <dtype>-<attention>, dtype bf16|fp16|fp32, attention sdpa|eager|eagerllm (eager in the language model only,
the vision tower stays on SDPA; full eager attention does not fit in 24 GB at bf16).
usage: python eval/robust_eval.py <setup> <run dir>...   (a run dir holds generated/, e.g. runs/ablation/full
written by eval/run_variants.py --keep-images)  -> runs/robust/<setup>.json, keyed by run dir name"""
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
cfg, runs = sys.argv[1], [Path(r).resolve() for r in sys.argv[2:]]
os.chdir(ROOT / 'starterkit_track_a')
sys.path.insert(0, '.')
from evaluator_cli import TrackADataLoader  # noqa: E402
from image_metrics_utils import Qwen25VLAnalyzer  # noqa: E402
from track_a_metrics import evaluate_failure_rate  # noqa: E402


class NumericAnalyzer(Qwen25VLAnalyzer):
    """The official analyzer (same prompt, decoding and parsing), with the model in a chosen numeric setup."""

    def __init__(self, dtype, attn):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.model_name, self.revision, self.seed = 'Qwen/Qwen2.5-VL-3B-Instruct', 'main', 0
        self.DETERMINISTIC_SETTINGS = {'temperature': 0.0, 'top_p': 0.0, 'max_tokens': 512}
        self.device = 'cuda'
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        if attn == 'eagerllm':
            attn = {'text_config': 'eager', 'vision_config': 'sdpa', '': 'eager'}
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_name, torch_dtype=dtype, attn_implementation=attn, device_map='cuda').eval()


dt, attn = cfg.split('-')
an = NumericAnalyzer({'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[dt], attn)
_orig, _cache = an.classify_features, {}


def cached(image, fv):
    k = (hash(image.tobytes()), image.size)
    if k not in _cache:
        _cache[k] = _orig(image, fv)
    return _cache[k]


an.classify_features = cached
out_p = ROOT / 'runs' / 'robust' / f'{cfg}.json'
out_p.parent.mkdir(parents=True, exist_ok=True)
res = json.loads(out_p.read_text()) if out_p.exists() else {}
for run in runs:
    if run.name in res:
        continue
    t0 = time.time()
    folders = TrackADataLoader().load(run, ROOT / 'data')
    r = evaluate_failure_rate(folders, an)
    res[run.name] = {'failure_rate': r['failure_rate'], 'failures': r['failures'],
                     'feature_failure_rate': r['feature_failure_rate'],
                     'images': [{k: row[k] for k in ('image', 'failure', 'feature_matches', 'real_prediction',
                                                      'generated_prediction')} for row in r['images']]}
    out_p.write_text(json.dumps(res, indent=1, default=str))
    print(f'{cfg} {run.name} fail {r["failures"]}/{r["executed"]} feat_fail {r["feature_failure_rate"]:.4f} '
          f'{time.time() - t0:.0f}s', flush=True)
print('DONE', cfg)
