# Mirage: Camera Calibration and Prior-Guided Search for Failure-Revealing In-Car Images

This repository holds the code for team Mangojump's solution to Track A of the ISU-Challenge at ICSE 2027. The
translator has no trained weights; its calibration statistics are the JSON files in `translator/`.

`translator/` is the submission that the official evaluation ran.

## Layout

```
translator/   the submitted translator: translator.py, sut.py, Dockerfile, ta_params.json and the statistics
              files gain.json, tone.json, prior.json (see translator/README.md)
stats/        builders of the statistics files from the 30 public photo pairs
eval/         the official evaluation without the SAM step, and the numeric-robustness re-check
analysis/     the paper's ablation and fault-attribution scripts
```

## Setup

You need Python 3.11, PyTorch 2.6 with CUDA 12.4, and a GPU with 12 GB or more.

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install transformers accelerate numpy pillow scipy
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
python stats/build_gain.py data translator    # gain.json: 20 x 11 grids of photo and colour-mapped render, contrast
python stats/build_tone.py data translator/tone.json   # tone.json: quantile function of each photo's pooled RGB
```

Both commands reproduce the shipped files byte for byte. `prior.json` holds the system under test's answers on the
public photos per labelled context, pooled over four numeric setups (GPU, precision, attention kernel), together with
the flip rates across setups. `stats/prior_xhw.py --dump-prior` built it from the recorded answers. Those answer pools
are not part of this release.

## Translation and evaluation

```bash
cd starterkit_track_a
python translate_cli.py --translator-dir ../translator --data-dir ../data --output ../runs/mirage
python ../eval/eval_nosam.py ../runs/mirage                                # -> runs/mirage/report_nosam.json
python ../eval/robust_eval.py bf16-eager,fp32-sdpa ../runs/mirage/generated
```

`eval_nosam.py` runs the official evaluator's functions without the SAM structure check. Appearance-only edits do not
change structure, and that check is slow.

## Analysis

```bash
python analysis/ablation_variants.py runs/ablation_variants   # one translator per removed component (Table II)
ISU_ROOT=. python analysis/ablation.py                        # ablation table from the evaluated runs
ISU_ROOT=. python analysis/fault_attribution.py mirage    # who is wrong when the answers differ (paper, RQ3)
```

## Licence

The code and statistics files are released under the Apache License 2.0. The challenge data is MIT-licensed. The
system under test, Qwen2.5-VL-3B-Instruct, is under the Qwen Research License. It is downloaded, not redistributed.
