# Mirage: Realism from the Camera, Failures from the Edits

This repository holds the code for team Mangojump's solution to Track A of the ISU-Challenge at ICSE 2027. The
translator has no trained weights. Its calibration statistics are the JSON files in `translator/`.

`translator/` is the final submission, file for file, that the official evaluation ran (paper, Table I). Only
`translator/README.md` was updated after the submission, so that it describes the submitted configuration
(fitness selection, called utility in the code, child-seat stage, time limits).

## Layout

```
translator/   the submitted translator: translator.py, sut.py, Dockerfile, ta_params.json and the statistics
              files gain.json, tone.json, lcorr.json, prior.json (see translator/README.md)
stats/        builders of the statistics files from the 30 public photo pairs
eval/         the official evaluation without the SAM step, the variant runner and the numeric-robustness check
analysis/     the ablation variants (with the identity translator) and the scripts for Table II, Table III (RQ3),
              SAM IoU, the recalibration sensitivity and the validity check
results/      the recorded runs behind them, and results/validity/ with the inspected scenes
```

## Setup

You need Python 3.11 or later, PyTorch 2.6 with CUDA 12.4, and a GPU with 24 GB (the fp32 robustness check needs
it; translation alone fits in 12 GB).

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r starterkit_track_a/requirements.txt torch==2.6.0 torchvision==0.21.0   # the evaluator's packages
```

The translator loads Qwen/Qwen2.5-VL-3B-Instruct at revision `66285546d2b821cf421d4f5eb2576359d3770cd3`. The
`Dockerfile` downloads it. Outside Docker, set `ISU_QWEN` to a local copy.

Run every command from the repository root. Put the challenge data and the starter kit's Track A folder there:

```
data/images/, data/labels/, data/instance_seg/, data/real/   (public paired scenes sample_00000-00029)
starterkit_track_a/                                          (evaluator_cli.py, track_a_metrics.py, ...)
```

## Statistics

The translator uses only statistics of the 30 public photo pairs. For a public scene, it leaves that scene's own
pair out of every statistic. It reads no photo at inference.

```bash
python stats/build_gain.py data translator    # gain.json: 20 x 11 grids of photo and color-mapped render, contrast
python stats/build_tone.py data translator/tone.json   # tone.json: quantile function of each photo's pooled RGB
python stats/build_lcorr.py data translator/lcorr.json # lcorr.json: mean luma of each photo's 12-pixel cells
```

The three commands reproduce the shipped files byte for byte. `lcorr.json` also holds the same cell grid for the
outputs of an earlier camera-only translation. Only the multiplicative luma correction reads that grid, and the submitted
configuration uses the additive one, so `build_lcorr.py` keeps it from the existing file unless you pass a folder of
base outputs.

`prior.json` holds the system under test's answers on the public photos per labeled context, pooled over four numeric
setups (GPU, precision, attention kernel), together with the flip rates across setups. `stats/prior_xhw.py
--dump-prior` built it from the recorded answers. Those answer pools are not part of this release.

## Translation and evaluation

```bash
cd starterkit_track_a
python translate_cli.py --translator-dir ../translator --data-dir ../data --output ../runs/mirage
python ../eval/eval_nosam.py ../runs/mirage                                # -> runs/mirage/report_nosam.json
```

`eval_nosam.py` runs the official evaluator's functions without the SAM structure check, which is slow.
`analysis/sam.py` runs that check separately (see below).

## Ablation (Table II)

`analysis/variants.json` lists one variant of `translator/` per removed component, the camera-only translation alone and the
identity translator. `eval/run_variants.py` translates and evaluates each variant on the 30 public scenes with the
official evaluator (without SAM) and keeps the generated images. `eval/robust_eval.py` repeats the official failure
check with the system under test in three other numeric setups.

```bash
python eval/run_variants.py analysis/variants.json --results runs/ablation --keep-images
for s in fp32-sdpa bf16-eagerllm fp16-sdpa; do python eval/robust_eval.py $s runs/ablation/*; done
python analysis/ablation.py runs        # Table II
python analysis/rq3.py runs             # RQ3: which features the SUT answers correctly on the public photos
```

`results/` holds the runs behind the paper (NVIDIA L4, PyTorch 2.6.0, transformers 4.57.6) without the images:
`summary.json`, the evaluator's `report.json` and the translator's pick log `picks.jsonl` per variant, and the
robustness answers per setup. `python analysis/ablation.py results` and `python analysis/rq3.py results` print the
paper's numbers from them.

## Table III, recalibration sensitivity and validity check

```bash
python analysis/table3.py                                  # Table III: scored public features by label
python analysis/sensitivity.py                             # RQ2: selection changes over a grid of kappa, a, b
python analysis/validity_failures.py results runs/validity.csv   # failing features per public scene, by kind
python analysis/validity_sheets.py runs/validity sample_00001 sample_00003   # render | output | photo
```

All four read the recorded runs in `results/`. `validity_sheets.py` re-renders the final configuration's picks
without the system under test, as `analysis/sam.py` does, and needs the public data in `data/`.

`results/validity/` holds the check behind the paper's Section IV (Data). A failure on a feature labeled absent is
wrong whether or not the edited region stays recognizable. The other eight failing public scenes fail only on present
objects. For each of them, a PNG shows the render, the generated image and the real photo with the failing features.
`checklist.csv` lists every failing feature with its kind and whether a human still recognizes the object.

## SAM IoU (RQ1)

`analysis/sam.py` runs the official SAM structure check on the 30 public scenes and compares the render with the real
photo, the camera-only translation and the final configuration. It re-renders both translations without the system under
test, the final configuration from the picks it recorded, and checks each image against the recorded per-image MSE,
so the recorded runs suffice:

```bash
python analysis/sam.py results runs/sam.json
```

`results/sam.json` holds the run behind the paper (RTX 3070, PyTorch 2.14.1, transformers 4.57.6). The photos are
not pixel-aligned with their renders, so their IoU also measures that misalignment.

Table I is the organizers' official evaluation of our leaderboard submission on the 30 withheld scenes.

## License

The code and statistics files are released under the Apache License 2.0. The challenge data is MIT-licensed. The
system under test, Qwen2.5-VL-3B-Instruct, is under the Qwen Research License. It is downloaded, not redistributed.
