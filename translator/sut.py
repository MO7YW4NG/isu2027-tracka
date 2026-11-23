"""The development system under test (Qwen2.5-VL-3B-Instruct), queried exactly like the Track A
failure check: same prompt, native-resolution image, greedy decoding, strict-JSON parsing."""
import json
import os

import numpy as np

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

# In the image the weights sit in a plain folder (Dockerfile: ISU_QWEN); elsewhere the pinned Hub revision.
MODEL = os.environ.get('ISU_QWEN') or 'Qwen/Qwen2.5-VL-3B-Instruct'
REVISION = None if os.path.isdir(MODEL) else '66285546d2b821cf421d4f5eb2576359d3770cd3'


_PLANS = {}


def _plan(cu, device):
    """Token positions of the attention windows, grouped by window length."""
    key = (tuple(cu), str(device))
    if key not in _PLANS:
        groups = {}
        for a, b in zip(cu[:-1], cu[1:]):
            if b > a:
                groups.setdefault(b - a, []).append(a)
        _PLANS[key] = [(L, torch.cat([torch.arange(a, a + L) for a in starts]).to(device))
                       for L, starts in groups.items()]
        if len(_PLANS) > 64:
            _PLANS.pop(next(iter(_PLANS)))
    return _PLANS[key]


def _grouped_vision_attention(self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None,
                              **kwargs):
    """Qwen2.5-VL vision attention with one SDPA call per window length instead of one per window (the
    windows are independent; the same computation with far fewer kernel launches)."""
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision
    n = hidden_states.shape[0]
    q, k, v = self.qkv(hidden_states).reshape(n, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
    out = torch.empty_like(v)
    H, D = v.shape[1], v.shape[2]
    for L, idx in _plan(cu_seqlens.tolist(), v.device):
        w = idx.numel() // L
        qq, kk, vv = (t.index_select(0, idx).view(w, L, H, D).transpose(1, 2) for t in (q, k, v))
        o = torch.nn.functional.scaled_dot_product_attention(qq, kk, vv, attn_mask=None, dropout_p=0.0,
                                                             scale=self.scaling, is_causal=False)
        out.index_copy_(0, idx, o.transpose(1, 2).reshape(w * L, H, D))
    return self.proj(out.reshape(n, -1).contiguous())


class QwenSUT:
    def __init__(self, device='cuda'):
        self.device = device
        self.processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL, revision=REVISION, torch_dtype='auto', device_map=device).eval()
        if os.environ.get('ISU_GROUPED_ATTN', '1') == '1':
            self._group_vision_attention()
        self._prep_ok = True     # prepared image inputs reproduce the processor's output (checked on first use)
        self._text_memo = {}     # text part of the processor's output per (prompt, image count, grids)

    @torch.inference_mode()
    def prepare(self, images):
        """The image part of the processor's output (no tokeniser): safe to compute in a background thread
        while the model runs on the previous batch."""
        return dict(self.processor.image_processor(images=list(images), return_tensors='pt'))

    def _inputs(self, text, images, prepared=None):
        """The processor's output for these images. With `prepared` (the image part, computed ahead), the text
        part comes from a memo: it depends only on the prompt, the number of images and their grids. The first
        use of each key is compared with the processor's own output; any difference turns the memo off."""
        if prepared is None or not self._prep_ok:
            return self.processor(text=[text] * len(images), images=list(images), padding=True, return_tensors='pt')
        key = (text, len(images), tuple(map(tuple, prepared['image_grid_thw'].tolist())))
        memo = self._text_memo.get(key)
        if memo is None:
            full = self.processor(text=[text] * len(images), images=list(images), padding=True, return_tensors='pt')
            if not (set(full) >= set(prepared) and all(torch.equal(full[k], prepared[k]) for k in prepared)):
                self._prep_ok = False
                return full
            self._text_memo[key] = {k: v for k, v in full.items() if k not in prepared}
            return full
        return {**memo, **prepared}

    @torch.inference_mode()
    def _group_vision_attention(self):
        """Use the grouped window attention only if it reproduces the library's own output exactly here."""
        import types
        try:
            if getattr(self.model.config.vision_config, '_attn_implementation', None) != 'sdpa':
                return
            blocks = self.model.model.visual.blocks
            attn = blocks[0].attn
            g = torch.Generator(device='cpu').manual_seed(0)
            dim = attn.qkv.in_features
            h = torch.randn(200, dim, generator=g).to(self.device, attn.qkv.weight.dtype)
            cu = torch.tensor([0, 64, 128, 192, 200], dtype=torch.int32, device=self.device)
            hd = dim // attn.num_heads
            ang = torch.randn(200, hd // 2, generator=g).to(self.device)
            emb = torch.cat([ang, ang], -1)
            pe = (emb.cos(), emb.sin())
            ref = attn.forward(h, cu_seqlens=cu, position_embeddings=pe)
            new = _grouped_vision_attention(attn, h, cu_seqlens=cu, position_embeddings=pe)
            if not torch.equal(ref, new):
                return
            for blk in blocks:
                blk.attn.forward = types.MethodType(_grouped_vision_attention, blk.attn)
        except Exception:
            return

    @torch.inference_mode()
    def classify_batch(self, images, feature_values):
        """One image: exactly the check's computation. Several equal-size images: one batched generate
        (no padding, same prompt), a fast approximation used only to screen candidates."""
        schema = {k: sorted(str(v) for v in vals) for k, vals in feature_values.items()}
        prompt = ("Inspect this in-car image and classify every requested scene feature. "
                  "Return exactly one allowed value for each feature as strict JSON only. "
                  "Use UNKNOWN only when a feature cannot be determined. "
                  f"Allowed values: {json.dumps(schema, ensure_ascii=True)}")
        messages = [{'role': 'user', 'content': [{'type': 'image', 'image': images[0]},
                                                 {'type': 'text', 'text': prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text] * len(images), images=list(images), padding=True, return_tensors='pt')
        inputs = {k: v.to(self.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        out = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)
        answers = self.processor.batch_decode(out[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        return [self._parse(a) for a in answers]

    @torch.inference_mode()
    def classify_batch_scored(self, images, feature_values, guess=None, max_iter=24, tie=0.0, max_alt=2,
                              need_alt=None, prepared=None):
        """Fast screening without autoregressive decoding. A candidate answer is written in the model's own
        format (`{`, one `"feature": ["VALUE"]` line per feature in schema order, `}`); the images and prompt
        are run once, then only answer texts are re-run on the cached prompt. Every decision (the value of
        a feature, or leaving a feature's line out, which the model sometimes does) is checked against its
        alternative answer text at the first token where the two differ, as greedy decoding would decide
        it there. Decisions are updated until none changes. Features left out are returned as missing."""
        tok = self.processor.tokenizer
        keys = list(feature_values)
        opts = {k: sorted({str(v) for v in feature_values[k]} | {'UNKNOWN'}) for k in keys}
        schema = {k: sorted(str(v) for v in vals) for k, vals in feature_values.items()}
        prompt = ("Inspect this in-car image and classify every requested scene feature. "
                  "Return exactly one allowed value for each feature as strict JSON only. "
                  "Use UNKNOWN only when a feature cannot be determined. "
                  f"Allowed values: {json.dumps(schema, ensure_ascii=True)}")
        messages = [{'role': 'user', 'content': [{'type': 'image', 'image': images[0]},
                                                 {'type': 'text', 'text': prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._inputs(text, images, prepared)
        inputs = {k: v.to(self.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        n, P = inputs['input_ids'].shape
        model = self.model
        pos, _ = model.model.get_rope_index(inputs['input_ids'], inputs['image_grid_thw'], None,
                                            inputs['attention_mask'])
        cache = model.model(**inputs, position_ids=pos, use_cache=True).past_key_values
        W = model.lm_head.weight

        def write(v, skip):
            ks = [k for k in keys if k not in skip]
            return '{\n' + ''.join(f'  "{k}": ["{v[k]}"]' + (',' if i < len(ks) - 1 else '') + '\n'
                                   for i, k in enumerate(ks)) + '}'

        memo = {}

        def tk(texts):   # answer texts repeat across passes: tokenise each text once (ids as arrays)
            miss = [t for t in dict.fromkeys(texts) if t not in memo]
            if miss:
                for t, ids in zip(miss, tok(miss, add_special_tokens=False)['input_ids']):
                    memo[t] = np.asarray(ids, np.int64)
            return [memo[t] for t in texts]

        def solve(vals, skips, frozen, mask, last):
            """Update the decisions of every answer (in place) until none changes; frozen features keep
            their value and layout. Returns per answer: still moving, last-pass decision margins."""
            m_ = len(vals)
            moving = [True] * m_
            margins = [[] for _ in range(m_)]   # (position, kind, feature, option, margin) per decision
            # An answer with no change in a pass is final: its row depends only on its own text, so it would
            # not change later either. Final answers keep their text in the batch and are not re-examined.
            final = [False] * m_
            cur_ids = [None] * m_
            for _ in range(max_iter):
                alts = [None] * m_    # alts[b]: (kind, key, option, divergence position, cur token, alt token)
                for b, (v, sk, fz) in enumerate(zip(vals, skips, frozen)):
                    if final[b]:
                        continue
                    cur = tk([write(v, sk)])[0]
                    cand = []
                    for k in keys:
                        if k in fz:
                            continue
                        if k in sk:
                            cand.append(('keep', k, None, write(v, sk - {k})))
                            continue
                        cand += [('value', k, o, write({**v, k: o}, sk)) for o in opts[k] if o != v[k]]
                        if len(sk) < len(keys) - 1:
                            cand.append(('skip', k, None, write(v, sk | {k})))
                    enc = tk([c[3] for c in cand]) if cand else []
                    row = []
                    for c, a in zip(cand, enc):
                        ln = min(len(cur), len(a))
                        nz = np.flatnonzero(cur[:ln] != a[:ln])
                        d = int(nz[0]) if len(nz) else (ln if len(cur) != len(a) else None)
                        if d is not None and 1 <= d < ln:
                            row.append((c[0], c[1], c[2], d, int(cur[d]), int(a[d])))
                    cur_ids[b] = cur
                    alts[b] = row
                L = max(map(len, cur_ids))
                a_ids = torch.full((m_, L), tok.pad_token_id or 0, dtype=torch.long)
                a_mask = torch.zeros((m_, L), dtype=torch.long)
                for b, t in enumerate(cur_ids):
                    a_ids[b, :len(t)] = torch.from_numpy(t)
                    a_mask[b, :len(t)] = 1
                a_ids, a_mask = a_ids.to(self.device), a_mask.to(self.device)
                a_pos = (last + 1 + torch.arange(L, device=self.device)).to(pos.dtype)
                h = model.model(input_ids=a_ids, attention_mask=torch.cat([mask, a_mask], 1),
                                position_ids=a_pos, past_key_values=cache, use_cache=True,
                                cache_position=torch.arange(P, P + L, device=self.device)).last_hidden_state
                cache.crop(P)
                changed = False
                for b in range(m_):
                    if final[b]:
                        continue
                    moving[b] = False
                    if not alts[b]:
                        margins[b] = []
                        final[b] = True
                        continue
                    at = torch.tensor([r[3] - 1 for r in alts[b]], device=self.device)
                    ct = torch.tensor([r[4] for r in alts[b]], device=self.device)
                    xt = torch.tensor([r[5] for r in alts[b]], device=self.device)
                    hb = h[b, at]                                                 # (decisions, hidden)
                    margin = ((W[xt] - W[ct]) * hb).sum(-1).float().tolist()      # > 0: alternative preferred
                    margins[b] = [(r[3], r[0], r[1], r[2], m) for r, m in zip(alts[b], margin)]
                    flips = sorted((r[3], -m, r) for r, m in zip(alts[b], margin) if m > 0)
                    if not flips:
                        final[b] = True
                        continue
                    changed = moving[b] = True
                    d0 = flips[0][0]
                    done, layout = set(), False
                    for d, _, (kind, k, o, *_r) in flips:
                        if k in done or (kind != 'value' and (d > d0 or layout)):
                            continue   # one change of the answer layout per pass, at the earliest position
                        layout = layout or kind != 'value'
                        if kind == 'value':
                            if d > d0 and flips[0][2][0] != 'value':
                                continue   # values after a layout change are re-checked on the next pass
                            vals[b][k] = o
                        elif kind == 'skip':
                            skips[b].add(k)
                        else:
                            skips[b].discard(k)
                        done.add(k)
                if not changed:
                    break
            return moving, margins

        guess = {k: str(v) for k, v in (guess or {}).items()}
        vals = [{k: guess[k] if guess.get(k) in opts[k] else opts[k][0] for k in keys} for _ in images]
        skips = [set() for _ in images]
        moving, margins = solve(vals, skips, [set()] * n, inputs['attention_mask'], pos[:, :, -1:])
        out = [{k: v[k] for k in keys if k not in sk} for v, sk in zip(vals, skips)]
        self.last_unsettled = sum(moving)
        self.last_margins = margins
        # Near ties: a decision the model takes by less than `tie` logits can go either way under the check's
        # own (single-image) arithmetic, and the decisions after it follow it. For the closest ties of each
        # answer, the decision is taken the other way and frozen, and the rest re-settled on the same cache:
        # the answer the check may give instead. self.last_alts[b]: [(margin, answer), ...]
        alts_out = [[] for _ in range(n)]
        if tie > 0:
            jobs = []
            for b in range(n):
                if moving[b] or (need_alt is not None and not need_alt(out[b])):
                    continue   # unsettled, or no near tie could change how this candidate is ranked
                seen = set()
                for d, kind, k, o, m in sorted(margins[b], key=lambda r: -r[4]):
                    if m <= -tie or len(seen) >= max_alt:
                        break
                    if k in seen:
                        continue
                    seen.add(k)
                    v, sk = dict(vals[b]), set(skips[b])
                    if kind == 'value':
                        v[k] = o
                    elif kind == 'skip':
                        sk.add(k)
                    else:
                        sk.discard(k)
                    jobs.append((b, m, v, sk, {k}))
            if jobs:
                idx = torch.tensor([j[0] for j in jobs], device=self.device)
                cache.reorder_cache(idx)
                jv, js = [j[2] for j in jobs], [j[3] for j in jobs]
                mv, _ = solve(jv, js, [j[4] for j in jobs], inputs['attention_mask'][idx], pos[:, idx, -1:])
                for j, v, sk, mov in zip(jobs, jv, js, mv):
                    if not mov:
                        alts_out[j[0]].append((j[1], {k: v[k] for k in keys if k not in sk}))
        self.last_alts = alts_out
        if any(moving):   # not settled within max_iter: decode those images exactly (rare)
            idx = [b for b in range(n) if moving[b]]
            for b, a in zip(idx, self.classify_batch([images[b] for b in idx], feature_values)):
                out[b] = a
        return out

    def classify(self, image, feature_values):
        return self.classify_batch([image], feature_values)[0]

    @staticmethod
    def _parse(answer):
        t = answer.strip()
        if t.startswith('```'):
            t = t.split('\n', 1)[-1].rsplit('```', 1)[0]
        try:
            pred = json.loads(t)
        except json.JSONDecodeError:
            return {}
        if not isinstance(pred, dict):
            return {}
        return {k: v[0] if isinstance(v, list) and len(v) == 1 else v for k, v in pred.items()}
