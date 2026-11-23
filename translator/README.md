# no-27 Track A translator

`translator.py` defines `create_translator(device)`. `translate(image, auxiliary_data)` returns an RGB image
of the input size. It uses the simulated image, the scene `label`, and the `segmentation` image. It does not use
`canny` or `depth`.

## What it does

1. Base appearance (`ta_params.json: base_ops`).
   - `lut`: a fixed per-channel colour lookup table maps the simulated colours toward the colour distribution of
     the public real photos (one table for all scenes).
   - `gain`: a smooth per-channel gain field (the camera's illumination and vignetting profile). `gain.json`
     holds, for each public paired scene, its real photo and its colour-mapped simulated image averaged over a
     coarse grid (`grid`). The gain is the mean real grid over the mean simulated grid, smoothed and upsampled.
     For a public scene, that scene is left out of both means.
   - `win`: the window (exterior) region is brightened toward the over-exposed look of the camera.
   - `adablur`: Gaussian blur whose radius is chosen per image so that the fine-scale grey contrast (mean
     squared difference of horizontal pixel pairs at distances 1-3) equals a fraction of the mean contrast of
     the public real photos (`gain.json: contrast`, the scene's own photo left out).
   - `mid<k>`: the band between Gaussian scales 3 and 32 px is scaled by k (the camera photos carry less
     mid-scale contrast than the render).
   - `tone`: one monotone curve for all channels maps the image's pooled RGB distribution to the typical tone
     curve of the camera (`tone.json`: per public scene, the quantile function of its real photo's pooled RGB
     values; the median over the public scenes is used, the scene's own photo left out).
   - Lighting regime. The camera photos taken at the two exposure settings in the scene label
     (`exposure_compensation` 0 or 2) differ in tone curve, illumination profile and fine grain. The primary base
     is calibrated per regime: `toner` is `tone` with the target curve taken from the photos of the scene's own
     regime; `gainr2` takes the gain field from the exposure-2 photos for exposure-2 scenes and the pooled one
     otherwise; `midd` is `mid` that does not lift dark detail inside the windows. The scene's own photo is left
     out of every target, as above.
   - The primary base is `lut, gainr2, win, midd, toner, adablur`, computed in one pass (`unclip_primary`).
   - A second base appearance (`tone_ops`: `lut, gain, win, tone, adablur`, pooled over both regimes and without
     `mid`) gives a sharper alternative. A candidate named `<edit>@t` is the edit applied to this second base;
     `tone_bonus` sets how much realism cost it carries relative to the primary base.
2. Candidate appearances. `CANDIDATES` in `translator.py` lists the edits. Each edit changes only pixel
   appearance:
   - recolouring or relighting of segmented objects (belts, phones, clothes, seats, luggage), keeping their
     shading;
   - local shadows and screen glow;
   - camera effects shown only around the driver and the rear objects (blur, motion blur, low resolution,
     sensor noise), with a soft edge;
   - a few global illumination or colour conditions;
   - composites `a+b`: edit `b` applied to the result of edit `a` (see the composition stage below).

   No object is added, removed, moved or reshaped. The seat belts and all other labelled objects stay where they
   are and stay visible.
3. Finishing (`finish_ops`, applied to every image that is checked or returned).
   - For the softening edits listed in `restore`, the fine-scale contrast is brought back to the base image's
     by sharpening the parts the edit left unchanged.
   - `jpeg80`: JPEG compression at quality 80.
   - `lq`: luma steps. Every channel of a pixel moves by the same amount so that the grey level falls on a step
     of 1.4 levels. Flat areas become flat in grey, as in the camera photos, and the colour histograms stay
     smooth.
   - `tnz`: fine luma grain (sigma 1.2, seeded by the scene stem), added only where the grey image is not flat
     (3x3 standard deviation above 2).
   - Exposure-2 scenes use `finish_e2` instead (`jpeg80`, then `tnz` with a lower flatness threshold, no luma
     steps): their photos are brighter and carry grain in more of the frame.
   - After the selection, a composite whose last edit changed neither the checked answers nor their scores is
     replaced by its parent image, which was checked in the same way (`strip_nogain`).
4. Selection. The development system under test (Qwen2.5-VL-3B-Instruct, queried with the evaluator's prompt;
   `sut.py`) answers the scored features for the candidates.
   - Candidates are checked in stages (`stages`): realistic edits first, stronger edits only when no earlier
     candidate qualifies. Candidates are rendered (4 threads) and checked in batches of `batch` images; the
     next batch is rendered, and its images are preprocessed for the model (one more thread), while the current
     one is checked. With `early_stop`, the search ends after the first batch that contains a qualifying
     candidate. The two base appearances share their common first operations and are finished at the same time.
   - Checking without token-by-token decoding (`scored`: true, `QwenSUT.classify_batch_scored`): the images and
     prompt are run once (the vision encoder's attention windows of equal length are computed in one call,
     the same computation as one call per window). The answer is written in the model's own JSON layout. Each
     value, and whether a feature's line is left out, is chosen where the model's next-token scores prefer it.
     The answer text is re-run until no choice changes.
     The first answer text is the system's most common real-photo answer in each context (`prior.json`);
     later stages start from the base image's settled answer.
   - Near ties (`tie`): the code can also score a candidate by the worse answer obtained when its closest
     decisions are taken the other way. This submission sets `tie` to 0, so each candidate is scored by its
     settled answer alone.
   - Score of an answer: the probability that the answers differ from the system's answers on a real photo of
     the same scene (`prior.json`), and the same without the single most decisive feature.
   - Feature groups: features that look at the same object form one group (phone; belt; co-driver seat
     objects; suitcase; child seat and baby; passengers). A group counts as differing when one of its features
     has a probability below `group_q` of getting the same answer as on a real photo.
   - A candidate qualifies when both scores pass the thresholds (`tau_p`, `tau_r`) and at least `min_groups`
     groups differ. Among qualifying candidates, the one with the lowest realism cost (`cost`) is returned
     (`@t` candidates get a small advantage, `tone_bonus`), then the one expected to change more features.
     Without a qualifying candidate, the one with the most differing groups is returned.
   - Composition stage (`compose` in `stages`): when no candidate qualifies yet, the best candidate so far is
     combined with local edits aimed at the groups that do not differ yet (`GROUP_EDITS`: belt and clothes
     colour, phone colour, child seat colour and lighting, rear-seat lighting and suitcase colour), and these composites
     are checked. A second composition stage runs only if the first one improved the best candidate.
   - The search stops after 75 s per scene; the limit is 120 s.
   - If anything fails, the base appearance is returned.

## Data used

- Competition base dataset only (MIT license): the simulated images, instance segmentation, labels, and the
  30 public paired scenes `sample_00000`-`sample_00029`. The withheld scenes are not used.
- `prior.json` holds answer statistics of the system under test on the public real photos, aggregated per
  feature context. For a public scene, that scene's own contribution is always subtracted (leave-one-out).
- `gain.json` holds coarse grids and contrast values of the public scenes (described above); for a public
  scene, its own entries are always left out.
- `tone.json` holds the quantile functions of the public real photos' pooled RGB values (described above);
  for a public scene, its own entry is always left out.
- The real photo of the scene being translated is never used. No real photo is read, retrieved or blended at
  inference.
- `ta_params.json` holds the colour tables (fit to the pooled public real photos), the base, tone and finishing
  operations, the candidate stages and costs, the group settings, and the search limits.
- `instance_seg_class_map.json` is the dataset's segmentation class map.

## External model and dependencies

- Qwen/Qwen2.5-VL-3B-Instruct, revision `66285546d2b821cf421d4f5eb2576359d3770cd3`. The `Dockerfile` downloads
  it while the image is built into `/opt/models/qwen25vl3b` (`ENV ISU_QWEN`). License: Qwen Research License
  (non-commercial research use); used here only for this research challenge.
- No packages beyond the base image (torch, transformers, accelerate, numpy, Pillow, scipy).
- Runs offline with a read-only file system. It writes nothing outside `/tmp`; log writes happen only when
  `TA_LOG` is set.
