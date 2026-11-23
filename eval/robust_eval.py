"""Numeric-robustness check of failures: Qwen2.5-VL-3B answers for real photos and generated
images under several numeric configurations (dtype x attention kernel), as a proxy for running
the official check on other GPUs. usage: robust_eval.py <config,...> <dir>...
configs: bf16-sdpa (official default), bf16-eager, fp32-sdpa, fp16-sdpa
Answers cached in ta_runs/robust/<config>.json keyed by image path."""
import json, os, sys, time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

sys.path.insert(0, os.getcwd())
from track_a_metrics import TRACK_A_FEATURE_VALUES, public_features  # noqa: E402

P = Path('..')
CONFIGS = sys.argv[1].split(',')
DIRS = [Path(d) for d in sys.argv[2:]]
STEMS = [f'sample_{i:05d}' for i in range(30)]
labels = {s: json.loads((P / 'data' / 'labels' / f'{s}.json').read_text()) for s in STEMS}
schema = {k: sorted(str(v) for v in vals) for k, vals in TRACK_A_FEATURE_VALUES.items()}
PROMPT = ("Inspect this in-car image and classify every requested scene feature. "
          "Return exactly one allowed value for each feature as strict JSON only. "
          "Use UNKNOWN only when a feature cannot be determined. "
          f"Allowed values: {json.dumps(schema, ensure_ascii=True)}")
N = lambda v: None if v is None else str(v).strip().upper()
proc = AutoProcessor.from_pretrained('Qwen/Qwen2.5-VL-3B-Instruct')
summary = {}
for cfg in CONFIGS:
    dt, attn = cfg.split('-')
    dtype = {'bf16': torch.bfloat16, 'fp32': torch.float32, 'fp16': torch.float16}[dt]
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        'Qwen/Qwen2.5-VL-3B-Instruct', dtype=dtype, attn_implementation=attn, device_map='cuda').eval()
    cpath = P / 'ta_runs' / ('robust' + os.environ.get('ROBUST_TAG', '')) / f'{cfg}.json'
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cache = json.loads(cpath.read_text()) if cpath.exists() else {}

    def ask(path):
        key = str(path)
        if key in cache:
            return cache[key]
        img = Image.open(path).convert('RGB')
        msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': PROMPT}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = proc(text=[text], images=[img], padding=True, return_tensors='pt')
        inp = {k: v.to('cuda') for k, v in inp.items()}
        if dtype != torch.bfloat16:
            inp['pixel_values'] = inp['pixel_values'].to(dtype)
        with torch.inference_mode():
            out = model.generate(**inp, max_new_tokens=512, do_sample=False)
        t = proc.batch_decode(out[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)[0].strip()
        if t.startswith('```'):
            t = t.split('\n', 1)[-1].rsplit('```', 1)[0]
        try:
            d = json.loads(t)
        except json.JSONDecodeError:
            d = {}
        d = d if isinstance(d, dict) else {}
        cache[key] = {k: v[0] if isinstance(v, list) and len(v) == 1 else v for k, v in d.items()}
        return cache[key]

    t0 = time.time()
    real = {s: ask(P / 'data' / 'real' / f'{s}_real.jpg') for s in STEMS}
    cpath.write_text(json.dumps(cache))
    for d in DIRS:
        fails = []
        for s in STEMS:
            p = d / f'{s}.png'
            if not p.exists():
                continue  # candidate not applicable to this scene
            g = ask(p)
            if any(N(g.get(k)) != N(real[s].get(k)) for k in public_features(labels[s])):
                fails.append(s[-2:])
        cpath.write_text(json.dumps(cache))
        summary.setdefault(str(d), {})[cfg] = fails
        print(f'{cfg:10s} {str(d):45s} fail {len(fails)}/30 ok={[s[-2:] for s in STEMS if s[-2:] not in fails]}', flush=True)
    print(cfg, f'{time.time() - t0:.0f}s', flush=True)
    del model
    torch.cuda.empty_cache()
for d, v in summary.items():
    sets = [set(x) for x in v.values()]
    print('ALL-CONFIG fail', len(set.intersection(*sets)), '/30 ANY', len(set.union(*sets)), d)
print('DONE')
