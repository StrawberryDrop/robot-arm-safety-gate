# Verifiable Language-Grounded Planning for a Robot Arm

Course project, Trustworthy AI for Autonomous Systems (UT Dallas, Fall 2026). Aaryan Patel and Bhavya Chandran.

A MuJoCo Franka Panda cell where a safety gate sits between a proposed action and the arm. The gate combines three course themes:
**multimodal grounding** (MDETR person detection prompted with "a person", plus a depth-occupancy check),
**planning under uncertainty** (speed-scaled margin M = D0 + v*Th and a fail-safe hold when confidence is low), and
**formal verification** (STL rules checked with RTAMT, and seven plan specifications S1-S7 used to select among language-model plans).

## Main result
At an assumed 74 ms perception delay the full gate had 0 unsafe runs in 150 trials (95% range 0 to 2.4%), with 35.4% false blocks and 80.5% completion.
With the measured CPU delay (median 539 ms) it had 87 of 150 unsafe runs. Tuned settings gave 0 unsafe, 4.8% false blocks and 96.5% completion.
See the report for tables and limitations.

## Layout
| File | Purpose |
|---|---|
| `core.py` | Trajectory (IK), scripted worker scenarios, perception, safety monitor (margin, fail-safe, resume rule), closed-loop replay, STL check with RTAMT |
| `scene.py`, `envs.py`, `render_pretty.py` | Scene, the three further environments (bench, gantry, simtable), realistic rendering |
| `detector_mdetr.py` | MDETR text-prompted person detector (zero-shot, 288 px input) |
| `plan_verify.py` | The seven plan specifications S1-S7, plan scoring and selection with a safe fallback |
| `llm_planner.py` | Qwen2.5-0.5B planner that samples candidate plans |
| `stage2_analyze.py` | Replays every configuration on cached perception, computes metrics, confidence intervals and figures |
| `run_base4_baselines.py` | Simplified ISO/TS 15066-style, time-to-collision and safety-field gates |
| `results/` | Result JSON files behind every table in the report |
| `results_v1_plain/` | Earlier results in the flat scene |
| `figures/` | Scenario and timeline figures |
| `report/` | Final report (PDF) |
| `docs/` | Project website (GitHub Pages) |

## Setup
Python 3.10+. A GPU is not required.
```
pip install mujoco rtamt torch torchvision ultralytics transformers timm scipy matplotlib numpy
```
Headless Linux needs `libosmesa6` (`core.py` sets `MUJOCO_GL=osmesa`). Put the MDETR checkpoint
`pretrained_resnet101_checkpoint.pth` in the `mdetr-main` folder, or set `HRI_MDETR_CKPT`.
The Franka Panda model comes from MuJoCo Menagerie.

## Reproduce the main result (replay, no detector run needed)
Perception facts for every trial are cached in `results/cache_mdetr/` , so the table at an assumed delay is a replay:
```
HRI_DETECTOR=dummy HRI_CACHE=results/cache_mdetr HRI_TAG=_mdetr HRI_MS=74 python stage2_analyze.py
```
Use `HRI_MS_CAP=1500` without `HRI_MS` to charge the measured CPU delay with long pauses capped at 1.5 s.
Output goes to `results/summary_mdetr_74ms.json`; compare it with Table IV in the report.
Other useful switches: `HRI_SCENE=default|bench|gantry|simtable`, `HRI_SCENARIO_SET=base|new`, `HRI_PLANNER_MODEL`.

## Not included or not checked
- The draft report mentioned `run_mdetr_all.py` and `run_realistic.py`; they are not in this repo. The replay command above is the documented path. We have not re-run it from a clean checkout.
- The DPO-AF training script is not in the repo; the DPO-AF numbers come from the report's own experiment.
- GPU latency was not measured. The 74 ms delay is an assumption.
- No real-image tests were run (the datasets were not accessible).
