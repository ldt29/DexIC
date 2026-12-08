# DexIC: Dexterous Humanoid Agile Object Interaction Control and Skill Composition via World Models

Official code repository for **DexIC**, a unified framework combining **differentiable robot–finger–object world-model control** with **statically checked, LLM-authored skill composition** and **automatic $\mathrm{SE}(2)$ cyclic locomotion retrieval** for dexterous humanoid object interaction.

## Overview

Humanoid object interaction requires tightly coupled control of whole-body balance, articulated multi-finger hands, and 6-DoF rigid-body object dynamics alongside consistent inter-skill transitions over long horizons. DexIC addresses this through four tightly integrated components:

1. **Five-Stage Interaction Reference Preparation (`dexic/data_prep`)** — Filters raw HOI-Retarget sequences, verifies convex collision decomposition and support settling, synthesizes aligned walking approach prefixes with constant vertical foot/object offsets, and runs two-stage 30 Hz arm/finger surface refinement with Savitzky–Golay smoothing ($\mathrm{SG}_{31}$) and 50 Hz resampling.
2. **Differentiable Robot–Finger–Object World Model & Policy Learning (`dexic/world_model`)** — Jointly predicts coupled floating-base, body, active/coupled finger, and 6-DoF object transitions $\hat{s}_{t+1} = F_\phi(s_t, a_t, \xi)$ with groupwise normalized losses, exact differentiable forward kinematics, contact-gated proximity and thumb–finger antipodal opposition objectives (**SCALE**), and short-horizon imagined rollout optimization (SHAC) for both **Unitree H2-Dex5** (61 active DoF + 8 passive followers) and **Unitree G1-Inspire** (41 active DoF + 12 mimic followers).
3. **Statically Checked Agent-Based Skill Composition (`dexic/composition`)** — Exposes verified interaction primitives through a skill registry, synthesizes bounded Python coroutine plans via an offline LLM planner validated by a strict AST whitelist (no arbitrary imports, reflection, external I/O, or unbounded loops), and executes continuous 50 Hz reset-free handoffs with stage-boundary feedback and geometric two-circle relay planning.
4. **Automatic $\mathrm{SE}(2)$ Cycle Retrieval & Continuation (`dexic/cyclic`)** — Extracts repeatable gait intervals from finite walking references on CPU, accumulates planar transforms $D = G_e G_s^{-1}$ across arbitrary horizons without drift, and applies cubic Hermite seam blending with $\mathrm{SO}(3)$ velocity recomputation.
5. **Operational Verification & 200 Hz Physical Grasp Audit (`dexic/evaluation`)** — Evaluates strict lift/slide task completion alongside vectorized 200 Hz contact-force, antipodal opposition, upward-load attribution, and mesh-penetration Grade A / B / C certification.

## Repository Structure

```text
DexIC/
├── assets/
│   └── h2_dex5/                        # Lightweight H2-Dex5 PD gain & foot-vertex configs
├── configs/
│   ├── h2_dex5_world_model.yaml        # H2-Dex5 world-model + SCALE contact objective config
│   ├── g1_inspire_world_model.yaml     # G1-Inspire world-model config
│   └── grasp_audit_protocol.yaml       # Strict operational verification & 200 Hz Grade A/B/C rules
├── dexic/
│   ├── paths.py                        # Env-driven asset/dataset path resolution
│   ├── data_prep/                      # Sec. 3.2: Curation, CoACD decomposition, two-stage hand refinement
│   │   ├── prepare_assets.py
│   │   ├── precise_decompose.py
│   │   ├── asset_contact_gates.py
│   │   ├── prepare_multiclip.py
│   │   ├── hand_polish.py
│   │   ├── hand_geom/                  # 30 Hz kinematic/capsule geometry & optimization utilities
│   │   └── hand_opt/                   # Grasp templates & temporal smoothing helpers
│   ├── world_model/                    # Sec. 3.3–3.4: Coupled differentiable dynamics & SHAC training
│   │   ├── h2/                         # Unitree H2 + Dex5 (61 active DoF, optional self-collision)
│   │   ├── g1/                         # Unitree G1 + Inspire (41 active DoF, mimic finger targets)
│   │   └── ablations/                  # PPO baseline, WM gradient isolation verifier, self-collision checks
│   ├── composition/                    # Sec. 3.5: Verified registry, AST validator, 50 Hz executors & planners
│   │   ├── code_plan.py                # Strict AST static analyzer & bounded coroutine sandbox
│   │   ├── loop_plan.py                # Long-range cyclic locomotion + skill composition contract
│   │   ├── registry.py                 # Verified skill registry (pre/postconditions & category bindings)
│   │   ├── native_runtime.py           # 50 Hz reset-free H2 executor
│   │   ├── g1_runtime.py               # 50 Hz reset-free G1 executor
│   │   ├── loop_runtime.py             # Long-distance stage-boundary feedback executor
│   │   ├── loop_walk.py                # Live SE(2) cyclic walking bridge
│   │   ├── geometry.py                 # Planar SE(2) & obstacle-clearance geometry helpers
│   │   ├── geometry_planner.py         # Dynamic geometric replanner (GEO) vs Fixed vs GPT
│   │   ├── circle_plan.py              # Two-circle annulus multi-hop relay solver
│   │   └── relay_planner.py            # Closed-loop multi-hop carry-and-place executor
│   ├── cyclic/                         # Sec. 3.6: Automatic SE(2) cycle retrieval & continuation
│   │   ├── cyclic_ref.py               # CPU cycle extraction, SE(2) accumulation & Hermite seam blending
│   │   ├── clock_contract.py           # Continuous phase-clock contract
│   │   ├── robot_reference.py          # H2/G1 reference schema & loaders
│   │   ├── sole_projector.py           # Foot-ground sole projection
│   │   ├── stance_projector.py         # Stance-phase consistency projection
│   │   ├── frozen_eval_g1.py           # Frozen G1 cyclic horizon evaluation
│   │   └── frozen_eval_h2_ppo.py       # Frozen H2 velocity/heading cyclic evaluation
│   └── evaluation/                     # Sec. 4 & Supp. Sec. C: Strict evaluators & 200 Hz grasp audit
│       ├── grasp_metrics.py            # Vectorized 200 Hz opposition, load-share & Grade A/B/C audit
│       ├── grasp_geometry.py           # CPU MuJoCo mesh-penetration & force-source audit
│       ├── eval_h2.py                  # H2-Dex5 strict lift/slide evaluator
│       ├── eval_g1.py                  # G1-Inspire strict lift/slide evaluator
│       ├── h2_score.py                 # Substep-verified H2 strict scorer
│       ├── h2_instrument.py            # Eager 200 Hz substep contact & state recorder
│       └── audit_object.py             # Floor-lift & sliding contact verifier
├── scripts/
│   ├── train_h2.py                     # CLI launcher for H2-Dex5 world-model training
│   ├── train_g1.py                     # CLI launcher for G1-Inspire world-model training
│   ├── extract_cycle.py                # CLI tool for CPU SE(2) cycle extraction
│   └── validate_plan.py                # CLI tool for static AST validation & dry-run of plans
└── tests/                              # Standalone CPU unit tests
```

## Installation

### 1. Core Python Package (CPU utilities, AST validator, SE(2) cyclic retrieval, grasp audit)

```bash
git clone https://github.com/ldt29/DexIC.git
cd DexIC
pip install -e ".[dev]"
```

### 2. GPU Physics Simulation (Training & Full Rollout Evaluation)

Training and batched GPU rollouts use **Isaac Lab (Newton backend with MuJoCo-Warp)** and PyTorch with CUDA:

- Install [Isaac Lab](https://github.com/isaac-sim/IsaacLab) with the Newton / `mujoco_warp` physics backend.
- Install optional simulation and data-preparation dependencies:

```bash
pip install -e ".[sim,data]"
```

### 3. External Robot & Object Assets

To keep the repository lightweight, large robot USD/MJCF meshes, object `.obj`/`.usd` assets, and curated HOI motion banks are configured via environment variables (see [`dexic/paths.py`](dexic/paths.py)):

| Environment Variable | Default Path | Description |
|---|---|---|
| `DEXIC_ASSETS_DIR` | `./assets` | Root directory for robot and object assets |
| `DEXIC_DATA_DIR` | `./data` | Root directory for prepared 50 Hz reference motions |
| `DEXIC_H2_MJCF` | `assets/h2_dex5/movable.xml` | Unitree H2 + Dex5 MJCF model |
| `DEXIC_H2_USD` | `assets/h2_dex5/movable.usda` | Unitree H2 + Dex5 USD asset |
| `DEXIC_H2_SELFCOL_USD` | `assets/h2_dex5/movable_selfcol.usda` | H2-Dex5 USD with self-collision pairs enabled |
| `DEXIC_G1_MJCF` | `assets/g1_inspire/inspire.xml` | Unitree G1 + Inspire MJCF model |
| `DEXIC_G1_USD` | `assets/g1_inspire/inspire.usda` | Unitree G1 + Inspire USD asset |
| `DEXIC_OBJECTS_DIR` | `assets/objects` | Prepared object USD, OBB, surface points, and manifests |
| `DEXIC_ENABLE_SELF_COLLISION` | `0` | Set to `1` to enable robot self-collision pairs during H2 training |

Upstream demonstration datasets can be obtained from [HOI-Retarget](https://github.com/leggedrobotics/hoi-retarget), OMOMO, and ParaHome.

## Quick Start

### Differentiable World-Model Training (H2-Dex5)

Train an H2-Dex5 policy with SCALE contact-gated proximity and thumb–finger opposition objectives:

```bash
H2_OBJECT=clothesstand \
CONTACT_VARIANT=SCALE \
python scripts/train_h2.py \
  --motion_dir data/h2/clothesstand/motions \
  --log_dir logs/h2_clothesstand_scale \
  --wm_object_grad FULL \
  --num_envs 128 \
  --seed 41 \
  --headless
```

Paired world-model ablations (Supp. Sec. E.1) are supported natively via `--wm_object_grad`:
- `FULL`: coupled robot–finger–object dynamics with full action $\to$ object gradients (default)
- `NO_OBJ_GRAD`: identical forward object predictions with stopped policy gradients through object dynamics
- `NO_OBJ_WM`: object state transitions omitted from the world model

### Differentiable World-Model Training (G1-Inspire)

```bash
python scripts/train_g1.py \
  --motion_dir data/g1/largebox/motions \
  --log_dir logs/g1_largebox \
  --num_envs 128 \
  --seed 41 \
  --headless
```

### Automatic $\mathrm{SE}(2)$ Cycle Retrieval (CPU)

Extract a repeatable gait segment and generate an arbitrary-horizon continuation with cubic Hermite seam blending:

```bash
python scripts/extract_cycle.py path/to/walk_ref.npz --output out_cycle.npz --cycles 20
```

### Statically Checking LLM-Authored Composition Plans (CPU)

Validate and dry-run a bounded Python generator plan against DexIC's AST whitelist and stage-boundary failure branches:

```bash
python scripts/validate_plan.py --plan path/to/plan.py --objects a b c --loop
```

To synthesize plans with an OpenAI-compatible LLM endpoint during offline planning (`mode='gpt'`), set:

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"   # optional
export DEXIC_LLM_MODEL="gpt-4o"                      # optional
```

### Running Unit Tests

```bash
pytest tests/
# or with Python stdlib unittest:
python3 -m unittest discover -s tests -v
```

## Key Quantitative Highlights

| Benchmark | Metric | DexIC | Baseline |
|---|---|---:|---:|
| G1-Inspire Matched Budget (9 h) | Held-out fixed / RSI lift completion | **60.0% / 76.7%** | 0.0% / 0.0% (PPO) |
| H2-Dex5 Clothes-Stand (18 h, 4 seeds) | Held-out lift completion (SCALE vs. kinematic) | **87.5%** (28/32) | 21.9% (7/32) |
| Paired World-Model Ablation (24 h, 4 seeds) | Floor-lamp / Clothes-stand train lifts | **23/32 & 16/32** | 0/32 & 0/32 (No Obj Grad / No Obj WM) |
| Long-Range Multi-Object Rearrangement (3–10 m) | Full-task completion (4 far layouts) | **9/10 – 10/10** | 0/10 (Finite Walk) |
| Physical Unitree G1 Hardware | Sequential approach–grasp–lift–place (1.3 kg box) | **10/10** | — |

## Citation

If you find DexIC useful in your research, please consider citing:

```bibtex
@article{dexic2026,
  title   = {DexIC: Dexterous Humanoid Agile Object Interaction Control and Skill Composition via World Models},
  author  = {DexIC Authors},
  year    = {2026}
}
```

## Acknowledgments

This codebase builds upon ideas and open-source components from [SuperMimic](https://github.com/SuperMimic), [HOI-Retarget](https://github.com/leggedrobotics/hoi-retarget), [Isaac Lab](https://github.com/isaac-sim/IsaacLab), and MuJoCo-Warp.
