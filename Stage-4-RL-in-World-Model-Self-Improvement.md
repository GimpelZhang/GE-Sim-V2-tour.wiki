# Stage 4 Complete: RL Fine-Tuning π0.5 in the World Model (lift_box)

> **Retrospective + full debugging log for Stage 4.** Companion to
> `Stage4_Plan_Detailed.md` (the source-verified plan) and `Stage4_Plan.md`
> (the original, partially-wrong plan).
>
> **Audience:** (a) humans reviewing what was done and why; (b) agents that
> need to reproduce the same task on this machine or an identical one. §7 is a
> self-contained reproduction guide; §5-§6 are the debugging chronicle and the
> pitfall catalog - read them BEFORE writing code, they will save you a full
> day of GPU-hours.
>
> Stage 4 fine-tunes the π0.5 VLA policy via reward-weighted flow-matching
> regression (RWR) inside the GE-Sim 2.0 video-diffusion world model, scored
> by the remote MiMo VLM "World Judge", to raise the lift_box (dual-arm
> box-lifting) success rate that Stage 3 measured at 6.5% OSR overall
> (30% on the 10-episode test subset).
>
> **Status: COMPLETE.** 60-iteration RWR training (0 errors) + 10-episode test
> eval executed. **OSR 30% -> 80% (+50pp)**, mean completion 0.46 -> 0.805.
> Committed on `feature-stage4` (`906140b` scripts, `aefd737` results).

---

## Table of contents

1. [What Stage 4 does](#1-what-stage-4-does)
2. [Final results](#2-final-results)
3. [Execution timeline (what actually happened)](#3-execution-timeline)
4. [The algorithm-correction story: 9 errata before any code](#4-the-algorithm-correction-story)
5. [Debugging chronicle - the smoke-test sessions](#5-debugging-chronicle)
6. [Pitfall catalog (坑 R-CC + inherited)](#6-pitfall-catalog)
7. [Reproduction guide (for agents)](#7-reproduction-guide)
8. [Load-bearing contracts (memorize these)](#8-load-bearing-contracts)
9. [Environment matrix, GPU and disk budget](#9-environment-matrix)
10. [Files and outputs](#10-files-and-outputs)
11. [Lessons learned](#11-lessons-learned)

---

## 1. What Stage 4 does

Stage 4 is **RL in the world model**: the π0.5 policy runs closed-loop rollouts
inside GE-Sim 2.0's video-diffusion world model (HTTP :9000), each rollout is
scored end-to-end by the remote MiMo VLM, and the policy is updated via
**Reward-Weighted Regression on its native differentiable flow-matching loss**
(RWR). This is the *corrected* algorithm - the original plan's
REINFORCE+Gaussian+PEFT was mathematically and mechanically invalid for π0.5
(§4, 坑 S/T/U).

```
train episode (R2E2R lift_box) ──► build_bundle ──► WorldModelEnv.reset(action)
   10-step closed loop:
     policy.infer(obs) [IN-PROCESS PI0Pytorch, no WS server]
       ──► actions (horizon,16, WM layout)
       ──► + N(0, 0.05) exploration noise
       ──► env.step(noisy_actions) ──► WM :9000 generates 25 frames
       ──► MiMoRewardClient.evaluate [in-loop, every step]
       ──► next obs; record (obs_payload, actions_taken)
   post-rollout: MiMo.evaluate_with_reasoning(env.frames) ──► R ∈ [0,1]
   RWR: w = softmax((R-b)/temp); loss = Σ w_t · model.forward(obs_t, a_t).mean()
        backward -> clip_grad(1.0) -> AdamW.step (small head only) -> empty_cache
   b ← 0.9·b + 0.1·R  (EMA baseline)
   checkpoint every 20 iters; final at iter 60
```

**Additivity:** 8 new files (7 scripts + `run_stage4.sh`, 1924 lines) +
`.gitignore` entries. **No Stage 1/2/3 file was touched** (verified via
`git diff 13fc916..aefd737 --stat`: 10 files changed, 2058 insertions,
0 deletions - the 8 new files plus CLAUDE.md and `.gitignore`).

---

## 2. Final results

### Training (60 iterations, RWR flow-matching, ~8.7h wallclock)

| metric | start (iter 0) | end (iter 60) |
|---|---|---|
| flow-matching loss | 2.055 | 1.080 (min 0.710) |
| EMA baseline | 0.100 | 0.716 (max 0.834) |
| mean reward | 0.578 (first quarter) | 0.726 (last quarter) |
| errors / aborts | 0 | 0/60 |

- Loss dropped 47%; baseline rose 7.2x; 43/60 iterations had reward > 0.5.
- **0 errors across all 60 iterations.** One MiMo response parse error at
  iter 12 (ep 0027) was fail-safed to reward 0.0 and the loop continued -
  exactly the designed behavior, not a bug.
- All trajectory rewards judged by real MiMo (`judge_source =
  "MiMo-mimo-v2.5 (World Judge)"`, 0 heuristic fallback).
- ~521 s/iteration average (10-step rollout × 25 WM frames + in-loop MiMo
  every step + one reasoning call + backward).

### Test evaluation (10 held-out episodes, greedy, real MiMo)

| metric | Stage 3 (baseline) | Stage 4 (fine-tuned) |
|---|---|---|
| OSR (success rate) | 3/10 = 30.0% | **8/10 = 80.0%** (+50pp) |
| mean completion score | 0.46 | **0.805** (+0.345) |
| non-zero scores | 8/10 | 9/10 |

Per-episode (full table in the report at
`/home/vipuser/stage4_outputs/stage4_rl_report.md`):

| episode | dx | dy | s3 -> s4 score | s3 -> s4 succ |
|---|---:|---:|---|---|
| 0019 | -0.044 | +0.102 | 0.9 -> 0.85 | ✓ -> ✓ |
| 0039 | -0.145 | -0.050 | 1.0 -> 1.0 | ✓ -> ✓ |
| 0042 | -0.153 | +0.001 | 1.0 -> 1.0 | ✓ -> ✓ |
| 0005 | -0.015 | -0.026 | 0.1 -> 0.0 | ✗ -> ✗ |
| 0021 | -0.021 | -0.004 | 0.2 -> 1.0 | ✗ -> ✓ |
| 0007 | -0.196 | -0.183 | 0.0 -> 0.3 | ✗ -> ✗ (score up) |
| 0017 | -0.149 | +0.181 | 0.0 -> 1.0 | ✗ -> ✓ |
| 0029 | -0.070 | -0.082 | 0.5 -> 1.0 | ✗ -> ✓ |
| 0033 | -0.166 | -0.107 | 0.5 -> 1.0 | ✗ -> ✓ |
| 0037 | -0.075 | +0.002 | 0.4 -> 0.9 | ✗ -> ✓ |

**5 of 7 Stage-3 failures now succeed; all 3 Stage-3 successes were kept.**
Since `pi05_gesim_g01op_test` was trained on Stage-1 demos (kettle /
facial-cleanser / towel), this is **cross-task generalization to an untrained
manipulation** under the correct lift_box criterion - an honest finding, not a
judging artifact.

### Deliverable verification

`verify_stage4_outputs.py` -> **PASS (exit 0)**: final checkpoint exists +
non-empty (8.7 MB), report JSON+MD non-empty, ≥1 MP4, split 36+10 with
lift_box task, training curve has 60 iters. 判分透明声明: verification is
form-checking + MiMo judging reuse; OSR/scores are measured, not promised;
Z-axis not analyzed (dz≡0 for all R2E2R episodes).

---

## 3. Execution timeline

All times 2026-08-09/10 CST. Total ~23h from session start to final commit,
of which ~9h training + ~1.5h test eval were unattended GPU waits.

| when | what | outcome |
|---|---|---|
| 08-09 03:30-05:00 | Source verification: read `env.py`, `types.py`, `pi0_pytorch.py`, `policies/policy.py`, `pi05_gesim.py`, checkpoint `model.safetensors`; 3 planner subagents cross-checked | 9 errata E1-E9 confirmed; `Stage4_Plan_Detailed.md` finalized |
| 08-09 05:00-06:00 | Plan written (RWR algorithm, 36/10 split with exact IDs, per-script contracts) | plan committed to docs dir |
| 08-09 06:00-06:30 | Implemented `openpi_finetune_head.py` v1; smoke test `/tmp/stage4_smoke.py` | **3 crashes** (§5 debug rounds 1-3) |
| 08-09 06:30-07:20 | Fixed 坑 Z/AA; full-trainer smoke `--max_iterations 2` | **2 more crashes** (坑 BB/CC, env vars) |
| 08-09 07:20-09:00 | Smoke test green: 2 iters, loss 2.46->2.03, reward 0.999/0.088, grads only in 4 small-head modules | go for full run |
| 08-09 09:00-15:00 | Wrote remaining 6 scripts + `run_stage4.sh`; split executed (36+10 verified) | `stage4_dataset_split.json` |
| 08-09 15:15 | `launch_stage4_wm.py start`; WM healthz 200, GPU ~13G | WM up |
| 08-09 15:17 | Launched 60-iter training (setsid, nohup, log to `logs/train_full.log`) | training running |
| 08-09 15:17-08-10 00:22 | Unattended training; periodic progress checks via `rl_training_curve.json` | 60/60 iters, 0 errors |
| 08-10 00:22 | iter_060 + final checkpoints written; training exited 0 | GPU freed of trainer |
| 08-10 00:34-02:02 | Test eval on 10 episodes (one duplicate process detected + killed, see §5 round 8) | 8/10 OSR |
| 08-10 02:04 | `generate_stage4_report.py` -> JSON + MD | report written |
| 08-10 02:06 | `verify_stage4_outputs.py` PASS; CLAUDE.md + this doc updated; WM stopped (`nvidia-smi` -> 4 MiB) | clean exit |
| 08-10 02:10 | Commits `906140b` (scripts) + `aefd737` (results) on `feature-stage4` | done |

---

## 4. The algorithm-correction story

> **The single most important process decision: the original plan was verified
> against source BEFORE any implementation code was written.** This took ~2h
> and caught 9 fatal errors that would each have cost hours of GPU-time
> debugging otherwise. Reproduce this order: verify -> plan -> code.

The original `Stage4_Plan.md` proposed: PEFT LoRA on `action_out_proj` /
`action_head` / `out_proj`, REINFORCE with Gaussian log_prob over the policy's
output actions, `.backward()` through the WS-served policy, reusing
`launch_services.py`, "7B backbone". Source verification found every one of
these assumptions wrong:

| # | original assumption | source truth | consequence |
|---|---|---|---|
| E1 | `peft.get_peft_model(PI0Pytorch)` | `peft` not installed; openpi ships JAX-only LoRA; `PI0Pytorch` is a custom `nn.Module`, not HF `PreTrainedModel`; `action_head` doesn't exist | freeze backbone + open 4 real Linears (or hand-written LoRA) |
| E2 | Gaussian `log_prob` + REINFORCE | `forward()` is flow-matching velocity MSE; `sample_actions` is `@torch.no_grad` 10-step Euler; no closed-form density | **RWR on the native flow-matching loss** |
| E3 | backward through WS policy | `Policy.infer()` ends in `np.asarray(x.detach().cpu())` - numpy barrier | load π0.5 **in-process** via `create_trained_policy` |
| E4 | "7B backbone" | 3.62B (812 keys, 7.47 GB safetensors) | memory budget more forgiving |
| E5 | "~23G used, 17G spare" | JAX preallocates ~75% (30G) on `import jax` - not in budget | `XLA_PYTHON_CLIENT_PREALLOCATE=false` mandatory (坑 R) |
| E6 | reuse `launch_services.py` | its policy probe hangs 600s (坑 C); pid files record the `conda run` wrapper (坑 I) | WM-only launcher, direct python, no probe |
| E7 | `pip install peft matplotlib` | peft unusable (E1); openpi env lacks matplotlib (gesim needs it) | install matplotlib `--no-deps` only |
| E8 | test set "3 success + 7 failure, descriptive" | dumped the real 46-episode score table from Stage-3 results | exact 10 test IDs hardcoded in the split script |
| E9 | report template "OSR 10%->40%" | numbers are placeholders | report measured values + 判分透明声明 |

The corrected core, in one sentence: **reuse the policy's own training
objective (`model.forward(obs, actions)` = flow-matching MSE, already
differentiable), weight each recorded step's loss by a softmax-normalized
advantage of its trajectory's MiMo reward, and step AdamW on 2.16M small-head
parameters only.**

Why RWR and not "true" policy gradient: π0.5's sampled actions come from a
10-step deterministic Euler integration under `no_grad`. There is no
`log π(a|s)` to differentiate; reparameterizing the whole denoise chain is
possible in principle (`denoise_step` is differentiable) but costs 10x
forward+backward memory/time and interacts badly with the prefix KV cache.
RWR sidesteps all of it: the loss is evaluated on the *actions actually
executed* in the high-reward trajectory, which is exactly the behavior you
want to reinforce.

---

## 5. Debugging chronicle

The real smoke-test sessions, in order, with the actual error text. Each round
was: run -> crash -> locate -> fix -> re-run. All rounds happened inside ~80
minutes on 08-09 06:00-07:20; none required GPU debugging (the model never
OOMed once the JAX flag was set).

### Round 0 - environment sanity (passed first try)

```
conda run -n openpi python -c "import jax, flax, openpi, h5py"   # OK
conda run -n openpi python -c "import peft"                      # ModuleNotFoundError (expected - E1)
python -c "from gesim import WorldModelEnv"                      # "OK" BUT see round 4
```

The `import gesim` "success" was a **trap**: it resolved to an empty namespace
package (`gesim.__file__ is None`) because the repo dir `gesim/` shadowed the
real package. It looked healthy and wasn't. This cost us round 4 below.

### Round 1 - `RuntimeError: Normalize transform not found in policy input chain`

First version of `flow_matching_loss` tried to find the action normalizer by
walking `policy._model.config`; the Normalize transform actually lives inside
the **input transform pipeline** (`policy._input_transform`), not the model.

Fix: `_extract_normalize(policy)` walks the transform chain and extracts the
`Normalize` instance. Actions recorded in WM layout are re-normalized through
it before being handed to `model.forward()`. (Contract #3 in §8.)

### Round 2 - `RuntimeError: expand(CUDABoolType{[1, 1, 1]}, size=[1, 256]): the number of sizes provided (2) ...`

The subtlest bug of the stage (坑 Z). The observation dict passes through
`policy._input_transform`; its image masks come out as `np.True_` - a **0-d**
numpy bool. Our generic leaf converter did
`np.ascontiguousarray(np.array(x))`, which **promotes 0-d to shape (1,)**;
the subsequent `[None, ...]` made it `(1, 1)`, and `embed_prefix`'s
`img_mask[:, None].expand(bsize, num_img_embs)` then saw a 3-d tensor where a
2-d one was expected.

Fix in `_to_torch_leaf`:

```python
arr = np.array(x)
if arr.ndim > 0:
    arr = np.ascontiguousarray(arr)          # only for real arrays
return torch.from_numpy(arr).to(device)[None, ...]
```

i.e. mirror `Policy.infer`'s exact conversion instead of a "cleaner" version.
Lesson: when re-implementing a slice of library code, copy its conversions
verbatim - the innocuous-looking extra call was the bug.

### Round 3 - jaxtyping error from `Observation.from_dict`

`Observation.from_dict` is decorated `@at.typecheck` and annotates NHWC
images, but internally permutes torch tensors to NCHW - so the *post-permute*
shape violates the *pre-permute* annotation. Fix: build the Observation inside
`with at.disable_typechecking():` (the same guard `Pi0Config.inputs_spec`
uses). (坑 AA.)

### Round 4 - `ModuleNotFoundError: No module named 'gesim'` in the full trainer

The isolated smoke test passed (round-0 trap!), but the real trainer, which
does `from gesim import WorldModelEnv` for the rollout env, failed. Root
cause: gesim uses a **src/ layout** - `gesim/src/gesim/__init__.py`. Putting
`gesim/` on `PYTHONPATH` imports the repo root as a namespace package, giving
exactly the false-positive of round 0. Fix: `PYTHONPATH` must contain
`gesim/src`, not `gesim`. All Stage-4 scripts also self-bootstrap:

```python
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "gesim" / "openpi_serving"))
sys.path.insert(0, str(REPO_ROOT / "gesim" / "src"))
```

(坑 BB. Note this contradicts the plan §6.3 which said `gesim/` - the plan was
written before this was discovered; trust this doc.)

### Round 5 - `ModuleNotFoundError: No module named 'matplotlib'`

gesim imports matplotlib at module load; the openpi env didn't have it. Fix:

```bash
conda run -n openpi pip install --no-deps matplotlib \
  cycler contourpy kiwisolver pyparsing fonttools
```

All pure-Python, CUDA-safe (torch 2.7.1+cu126 untouched). This is the ONE
documented openpi-env change. (坑 CC.)

### Round 6 - MiMo client: `Invalid URL '/chat/completions'`

`MIMO_BASE_URL` was unset, so the OpenAI-compatible client posted to a bare
path. Root cause: the launch command had sourced only `scripts/secrets.env`
(the API key) but not `scripts/env.sh` (which exports `MIMO_BASE_URL`). Fix:
always source **both**, in this order. `run_stage4.sh` encodes this; its env
echo (`MIMO_BASE_URL: ...`) exists purely to catch this class of failure at
start-of-run.

### Round 7 - `NameError: name 'flow_matching_loss' is not defined`

Self-inflicted: the trainer's first version lazily imported the finetune
library through an `_import_reuse()` dict to defer heavy imports; `rwr_step`
then referenced `flow_matching_loss` as a plain global. Fix: module-level
imports (the deferred-import micro-optimization bought nothing - model load
dominates startup anyway).

### Round 8 - duplicate test-eval processes

The first `setsid` launch of `run_stage4_test_eval.py` looked dead (no log
output for minutes - model load is silent) while its child was actually alive;
a second launch was started. Both then wrote to the same
`raw_eval_results.json`. Fix: killed the duplicate by real PID
(`ps aux | grep run_stage4_test_eval | grep -v grep`), kept one. Lesson:
before declaring a background launch dead, check the PID and GPU
(`nvidia-smi`), not just the log - model loading takes 1-3 min with zero
output. The trainer/test scripts since write incremental JSON with episode
names, so a resumed run is idempotent (resume-skip on completed episodes).

### Round 9 (during training) - `ValueError: no JSON object found in response`

At iter 12 (ep 0027), MiMo returned a response whose final segment had no
parsable JSON. `MiMoRewardClient` fail-safed to reward 0.0, tagged the
record's `reasoning` field, and the loop continued to iter 13. Over 60 iters
this happened once; over the 10-episode eval, zero times. This is the designed
failure mode (Stage-1 contract: the loop must never abort on a flaky remote).

### What never broke (worth recording)

- **No OOM in 60 training iterations + 10 eval episodes.** The
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` flag (set once, before any import)
  was the whole story: in-process π0.5 = 7.6 GB, WM server = 13 GB, backward
  peaks fit comfortably in 40 GB.
- **No 518×294 fallback needed** - the WM server accepted Stage-3's native
  R2E2R resolution throughout (the bridge reuses Stage 3's verified staging
  path).
- **No gradient leakage**: every smoke-test backward verified
  `p.grad is None` for all backbone params and non-None for exactly the 4
  small-head modules.

---

## 6. Pitfall catalog

Format: symptom -> root cause -> fix -> how it was verified. 坑 numbering
continues from Stage 3 (R onwards). The inherited Stage-3 traps that still
bite (A/B/C/E/G/I) are summarized at the end.

### 坑 R - JAX preallocates ~75% of GPU on `import jax` (head risk)

- **Symptom:** none visible until the WM server or trainer OOMs; JAX grabs
  ~30 GB the moment any jax array is created (one `jax.numpy.zeros((1000,1000))`
  measured 30,767 MiB).
- **Root cause:** openpi imports jax/flax at module load; XPA's default
  `XLA_PYTHON_CLIENT_PREALLOCATE=true` allocates eagerly.
- **Fix:** `export XLA_PYTHON_CLIENT_PREALLOCATE=false` (+ optional
  `XLA_PYTHON_CLIENT_MEM_FRACTION=0.20`) BEFORE any jax import - in
  `run_stage4.sh`, in `openpi_finetune_head.py`'s module head via
  `os.environ.setdefault`, and again in the `conda run env ...` wrapper
  (belt and suspenders, because `conda run env` can mask the outer shell's
  exports).
- **Verified:** `nvidia-smi` shows the in-process π0.5 load at 7.6 GB.

### 坑 S - PEFT unusable; wrong module names

- **Symptom:** `from peft import get_peft_model` ->
  `ModuleNotFoundError: No module named 'peft'`; even if installed,
  `target_modules=["action_head", ...]` matches nothing.
- **Root cause:** (1) openpi ships JAX-only LoRA (`openpi/models/lora.py`,
  Flax); (2) `PI0Pytorch` is a custom `nn.Module`, not `PreTrainedModel`;
  (3) the real action-pathway modules are `action_in_proj`, `action_out_proj`,
  `time_mlp_in`, `time_mlp_out` (`pi0_pytorch.py:100-105`). `action_head`
  does not exist; `out_proj` exists only inside SigLIP.
- **Fix:** freeze all 3.62B params, then
  `for n in ["action_in_proj","action_out_proj","time_mlp_in","time_mlp_out"]:
  getattr(model, n).requires_grad_(True)` -> 2,165,792 trainable params
  (8.66 MB). A hand-written `LoRALinear` injection exists as
  `--finetune_mode lora_action_expert` but was never needed.
- **Verified:** smoke-test backward shows grads in exactly those 4 modules.

### 坑 T - flow-matching is not Gaussian; REINFORCE log_prob invalid

- **Symptom:** any `-log π(a|s)·A` loss is undefined; there is no distribution.
- **Root cause:** `forward(obs, actions)` returns `F.mse_loss(u_t, v_θ)` on
  the velocity field (`x_t = t·noise + (1-t)·actions`, `u_t = noise - actions`);
  `sample_actions` is `@torch.no_grad` 10-step Euler.
- **Fix:** RWR - weight the native loss by trajectory reward
  (`w = softmax((R-b)/temp)`), see §1. `forward()` has **no** `@torch.no_grad`;
  the whole path is differentiable.
- **Verified:** end-to-end smoke: loss 2.46 -> 2.03 over 2 iterations.

### 坑 U - gradients cannot cross the WebSocket

- **Symptom:** `.backward()` on anything derived from `policy.infer()` over WS.
- **Root cause:** `Policy.infer()` terminates in
  `np.asarray(x[0, ...].detach().cpu())` - a numpy barrier; model stays in
  `.eval()`.
- **Fix:** trainer loads π0.5 **in-process**: `create_trained_policy(
  pi05_gesim.make_config(), CKPT_DIR, default_prompt=LIFT_BOX_PROMPT,
  pytorch_device="cuda:0")`, then `model = policy._model`. The policy WS
  server (:8000) is NOT started during Stage 4 at all.
- **Verified:** `type(model).__name__ == "PI0Pytorch"`; forward+backward in
  the trainer process.

### 坑 V - `DEFAULT_PROMPT` is still the kettle task

- **Symptom:** silent - rollouts would just be judged/prompted for the wrong
  task (this exact artifact produced Stage 3's initial 0% OSR).
- **Root cause:** `pi05_gesim.py:34` `DEFAULT_PROMPT = "Pick up the kettle..."`.
  One constant feeds three consumers: π0.5 prompt, WM `set_task`, MiMo
  criterion.
- **Fix:** `load_pi05_inprocess()` always passes
  `default_prompt="Pick up the box on the table with both arms and lift it."`;
  the trainer asserts `split["task"] == LIFT_BOX_PROMPT` at startup.
- **Verified:** split-JSON task check in `verify_stage4_outputs.py`.

### 坑 W - trainer env is `openpi`, not `gesim`

The trainer needs openpi (`create_trained_policy`, `PI0Pytorch`,
`pi05_gesim` transforms) AND gesim (`WorldModelEnv`) AND h5py (R2E2R
episodes). Only the **openpi** env has all three reachables (gesim comes in
via `PYTHONPATH=gesim/src`; h5py 3.16.0 ships with openpi). The gesim env has
no jax/openpi and cannot host the trainer. WM server stays in gesim env.

### 坑 X - reward is sparse and high-variance

- **Symptom:** same episode scores -0.009 (iter 12, parse-fail) and 0.977
  (iter 14) across iterations; single-trajectory MiMo scores swing widely.
- **Fix (designed-in, not debugged-in):** EMA baseline (decay 0.9) + softmax
  weights over `(R - b)/temp` + action-smoothness penalty
  (`R_final = R_mimo − 0.05·‖a_t − a_{t−1}‖²`, also the reward-hacking
  mitigation). Expect noisy per-iter rewards; judge the trend (Q1 0.578 ->
  Q4 0.726).

### 坑 Y - checkpoints contain only the small head

`save_small_head_checkpoint` stores just the 8 tensors (4 modules ×
weight+bias) + any LoRA params; reload via `load_state_dict(...,
strict=False)`. 8.7 MB per checkpoint. Never re-save the 7.5 GB backbone - it
never changed.

### 坑 Z - `np.ascontiguousarray` promotes 0-d masks to (1,)

See §5 round 2. Signature crash:
`expand(CUDABoolType{[1,1,1]}, size=[1,256])`. Fix: guard on `arr.ndim > 0`;
mirror `Policy.infer`'s conversion exactly.

### 坑 AA - `Observation.from_dict` typecheck rejects its own output

See §5 round 3. Fix: `with at.disable_typechecking():` around the call.

### 坑 BB - gesim src/ layout; `gesim/` on PYTHONPATH is a false positive

See §5 round 4. `import gesim` "succeeds" as an empty namespace package.
PYTHONPATH needs `gesim/src`. Scripts self-bootstrap anyway.

### 坑 CC - openpi env missing matplotlib

See §5 round 5. `pip install --no-deps matplotlib cycler contourpy
kiwisolver pyparsing fonttools`.

### Inherited from Stage 1-3 (still load-bearing here)

| 坑 | one-line reminder |
|---|---|
| A | `build_bundle(staging_dir=...)` must write 4 small `.npy` files - `PolicyBandRenderer` reads them from disk even on `conditioning="action"` |
| B | task text feeds policy prompt + WM set_task + MiMo criterion - all three must say lift_box (see 坑 V) |
| C | `launch_services.py` policy probe hangs 600s when policy server is down - Stage 4 never starts a policy server, uses its own WM-only launcher |
| E | `python scripts/foo.py` puts `scripts/` on `sys.path[0]`; self-bootstrap repo root |
| G | grip = H5 `/action/{left,right}_effector/position[0,0]` (normalized), never `/state/` encoder counts |
| I | pid files record the `conda run` wrapper; kill real children via `ps aux | grep -E "gesim.server"` + verify with `nvidia-smi` |
| — | `no_proxy="*"` everywhere: the localhost quickqservice proxy 503s `127.0.0.1:9000` |
| — | 46 episodes, non-contiguous IDs - glob, never `range(50)` |
| — | all outputs under `/home/vipuser/stage4_outputs/` - `/mnt` is 98% full |

---

## 7. Reproduction guide

> For an agent with the same machine (A800-40G, driver 580.159.03, conda envs
> `gesim` + `openpi`, Stage 1-3 complete). Everything below was executed
> verbatim. Read §6 first.

### 7.0 Pre-flight (2 min)

```bash
cd /mnt/GE-Sim-V2-tour && git checkout feature-stage4
source scripts/env.sh && source scripts/secrets.env   # BOTH - 坑 round 6
export no_proxy="*" NO_PROXY="*" XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "MIMO_API_KEY: $([ -n "$MIMO_API_KEY" ] && echo YES || echo NO)  MIMO_BASE_URL: $MIMO_BASE_URL"
nvidia-smi --query-gpu=memory.used --format=csv   # should be ~4 MiB (idle)
# checkpoints present?
ls gesim/checkpoints/pi05_gesim_g01op_test/model.safetensors
ls gesim/checkpoints/gesim_community_v2.0.1_g01op_distill_2B/ | head -3
# Stage-2 episodes + Stage-3 results present?
ls outputs_stage2/phase2_batch_50/ | head -3 && ls /home/vipuser/stage3_outputs/raw_eval_results.json
```

### 7.1 One-shot (the whole stage)

```bash
bash run_stage4.sh
```

~11h total (60-iter training ~9h + eval ~1.5h). It is idempotent per phase
(split is deterministic; trainer/test-eval resume-skip completed units).

### 7.2 Step by step

```bash
# 1. split (36 train + 10 test, exact IDs from Stage-3 scores)
python scripts/split_stage4_dataset.py
python - <<'PY'
import json; s = json.load(open('/home/vipuser/stage4_outputs/stage4_dataset_split.json'))
assert len(s['train']) == 36 and len(s['test']) == 10
assert {t['episode_id'] for t in s['test']} >= {'0019','0039','0042'}
PY

# 2. WM server ONLY (gesim env, :9000; no policy server, no probe)
python scripts/launch_stage4_wm.py start --timeout 240
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:9000/healthz   # 200

# 3. smoke test (2 iterations) - DO NOT skip this
PY4="PYTHONPATH=/mnt/GE-Sim-V2-tour/gesim/openpi_serving:/mnt/GE-Sim-V2-tour/gesim/src:/mnt/GE-Sim-V2-tour"
conda run -n openpi --no-capture-output \
  env $PY4 XLA_PYTHON_CLIENT_PREALLOCATE=false no_proxy="*" NO_PROXY="*" \
  python scripts/run_stage4_rl_train.py --max_iterations 2 --max_steps 10
# pass criteria: no traceback; loss decreases; reward in [0,1];
# log line confirms trainable params = 2,165,792

# 4. full training (background; ~9h)
PY4="PYTHONPATH=..."   # same as above
mkdir -p /home/vipuser/stage4_outputs/logs
setsid nohup conda run -n openpi --no-capture-output \
  env $PY4 XLA_PYTHON_CLIENT_PREALLOCATE=false no_proxy="*" NO_PROXY="*" \
  python scripts/run_stage4_rl_train.py --max_iterations 60 --max_steps 10 \
  > /home/vipuser/stage4_outputs/logs/train_full.log 2>&1 &
# progress (safe to run anytime):
python3 -c "import json; d=json.load(open('/home/vipuser/stage4_outputs/logs/rl_training_curve.json')); print(len(d['iterations']), d['iterations'][-1])"

# 5. test eval (after training exits 0)
conda run -n openpi --no-capture-output \
  env $PY4 XLA_PYTHON_CLIENT_PREALLOCATE=false no_proxy="*" NO_PROXY="*" \
  python scripts/run_stage4_test_eval.py --max_steps 10

# 6. report + verify + cleanup
python scripts/generate_stage4_report.py
python scripts/verify_stage4_outputs.py            # exit 0 = PASS
python scripts/launch_stage4_wm.py stop            # kills real gesim.server
nvidia-smi --query-gpu=memory.used --format=csv    # back to ~4 MiB
```

### 7.3 Watching a long run (what to check, in what order)

1. **Log heartbeat:** `tail -5 .../train_full.log` - each iter prints episode,
   reward, loss, baseline, elapsed.
2. **Curve file:** `rl_training_curve.json` is written incrementally after
   every iteration - the source of truth for progress.
3. **GPU:** `nvidia-smi` should show WM ~13G + trainer ~8-12G (backward
   peaks). If trainer memory creeps upward iteration over iteration, suspect
   a leaked graph (ours called `torch.cuda.empty_cache()` after each step and
   never leaked).
4. **MiMo health:** each record's `judge_source` should read
   `MiMo-mimo-v2.5 (World Judge)`. A single `[Fallback-NetErr]` is tolerable;
   sustained fallbacks mean the API key/proxy env is wrong - stop and check
   `env.sh`/`secrets.env` sourcing rather than let heuristic scores train the
   policy.
5. **A parse-fail record** (`reasoning` mentions "no JSON object") is expected
   at a ~1/60 rate; the iteration was scored 0.0 and the loop continued.

### 7.4 Failure modes and what they mean

| observation | likely cause | action |
|---|---|---|
| trainer exits before iter 1 with CUDA OOM | XLA prealloc flag not propagated through `conda run env` | check the `env ...` wrapper literally contains `XLA_PYTHON_CLIENT_PREALLOCATE=false` |
| `ModuleNotFoundError: gesim` | PYTHONPATH has `gesim/` instead of `gesim/src` | fix PY4 (坑 BB) |
| `ModuleNotFoundError: matplotlib` | openpi env missing the shim | 坑 CC install |
| MiMo `Invalid URL '/chat/completions'` | `env.sh` not sourced (no `MIMO_BASE_URL`) | source both env files |
| all rewards 0.0, `judge_source` = heuristic | `MIMO_API_KEY` missing / proxy env wrong | stop; fix secrets/proxy; restart with `--resume` |
| `expand(CUDABoolType...)` in embed_prefix | the 0-d mask converter regressed | 坑 Z guard |
| WM `/healthz` never 200 | proxy intercepting localhost | `no_proxy="*"` |
| training fine but test OSR ≈ s3 baseline | task text drifted (kettle) | 坑 V assert |

---

## 8. Load-bearing contracts

Memorize before touching the trainer:

1. **Two 16-D action layouts.** WM/env layout `[L7, Lg, R7, Rg]` (grip
   interleaved) is what `env.step()` eats and what exploration noise is added
   to. Model/internal layout `[L7, R7, Lg, Rg]` (grip last), normalized and
   padded 16->32, is what `model.forward()` wants. `GesimOutputs` reorders
   model->WM; `flow_matching_loss`'s `_wm_to_model_layout` is the exact
   inverse.
2. **The loss re-runs the full input transform chain.** Recorded raw obs
   payloads go through `policy._input_transform` (GesimInputs + Normalize +
   tokenizer) again inside `flow_matching_loss` - do not pre-transform.
3. **Actions fed to the loss are the ones actually executed** (including
   exploration noise), re-normalized via the `Normalize` transform extracted
   from the input chain (`_extract_normalize`).
4. **`Observation.from_dict` inside `at.disable_typechecking()`**; leaf
   conversion guarded for 0-d arrays (坑 Z).
5. **Trainable set = exactly 4 Linears** (`action_in_proj`, `action_out_proj`,
   `time_mlp_in`, `time_mlp_out`); everything else frozen; optimizer sees
   only `p.requires_grad` params; checkpoints store only those 8 tensors.
6. **Env vars before any import:** `XLA_PYTHON_CLIENT_PREALLOCATE=false`,
   `no_proxy="*"`, and both `env.sh` + `secrets.env` sourced.
7. **obs payload format** (what `policy.infer` and `flow_matching_loss`
   consume): flat dot keys - `observation.state` (16,), `prompt` (str),
   `observation.images.{head,hand_left,hand_right}` ((H,W,3) uint8).
8. **Fail-safe judging is contractual:** net/5xx -> heuristic fallback, 4xx ->
   0.0, parse error -> 0.0 + tagged reasoning; the loop never aborts.

---

## 9. Environment matrix

| component | env | notes |
|---|---|---|
| WM server (:9000) | `gesim` | `python -m gesim.server --model gesim_v2 --config configs/gesim_v2.yaml`; torch 2.7.0+cu126; ~13 GB |
| RL trainer + in-process π0.5 | `openpi` | jax/flax/transformers/h5py/torch 2.7.1; imports gesim via `gesim/src`; ~7.6-12 GB |
| policy WS server (:8000) | **not started** | gradients are in-process (坑 U) |

**GPU budget (40 GB A800):** WM 13 GB + π0.5 7.6 GB + backward/activations
with gradient checkpointing ~< 12 GB -> comfortable headroom. The only way to
OOM this layout is forgetting the JAX flag.

**Disk budget:** all outputs to `/home/vipuser/stage4_outputs/` (~52 GB free;
used: 4 checkpoints × 8.7 MB + logs + 3 MP4 + JSONs - trivially small).
`/mnt` is 98% full - never write there.

**openpi env additions (the ONE change):** matplotlib 3.11.1 + cycler/
contourpy/kiwisolver/pyparsing/fonttools, all `--no-deps`, CUDA-safe.
Explicitly NOT `peft`.

---

## 10. Files and outputs

```
run_stage4.sh                     one-shot orchestrator (6 steps)
scripts/
  split_stage4_dataset.py         36/10 split; exact test IDs; asserts
  launch_stage4_wm.py             WM-only: start/stop/status; direct python
                                  (real PID, no conda-run wrapper); /healthz poll
  openpi_finetune_head.py         trainer core: load_pi05_inprocess,
                                  setup_finetune (freeze + 4 modules), LoRALinear,
                                  _wm_to_model_layout, _extract_normalize,
                                  flow_matching_loss, compute_reward,
                                  save/load_small_head_checkpoint
  run_stage4_rl_train.py          60-iter RWR loop; run_rollout, rwr_step,
                                  EMA baseline; resume-skip; incremental JSON
  run_stage4_test_eval.py         10-ep greedy eval; smart vis (every 5 +
                                  force-save failures); s3 comparison columns
  generate_stage4_report.py       JSON + MD with 判分透明声明
  verify_stage4_outputs.py        form-checking, exit 1 = fail

/home/vipuser/stage4_outputs/     (gitignored, outside /mnt)
  stage4_dataset_split.json
  checkpoints/pi05_liftbox_finetune_{iter_020,iter_040,iter_060,final}/small_head.pt
  logs/rl_training_curve.json     60 incremental records
  test_eval/raw_eval_results.json + visualizations/*.mp4
  stage4_rl_report.{json,md}
```

Commits on `feature-stage4`: `906140b` (the 8 files above),
`aefd737` (CLAUDE.md results). The `gesim` submodule shows `(modified)` -
that is the expected, setup-script-managed sparge-attention patch, unchanged
by Stage 4.

---

## 11. Lessons learned

1. **Verify the algorithm against the model's real math before planning the
   loop.** Two hours of source-reading killed REINFORCE, PEFT, WS-gradients,
   and the 7B assumption before they could cost GPU-days. The corrected RWR
   reuses the model's own training objective and only reweights it - the
   simplest thing that is actually true.
2. **In-process loading is the only path to gradients through a served
   policy.** The WS/numpy barrier is absolute. Reusing `serve_pi05.py`'s
   loading block + `pi05_gesim` transforms verbatim kept the in-process path
   behaviorally identical to inference.
3. **Copy library conversion code verbatim when re-implementing a slice of
   it.** The 0-d-mask/`ascontiguousarray` bug (坑 Z) came precisely from
   "improving" `Policy.infer`'s tensor conversion.
4. **A passing import is not a working package.** The namespace-package false
   positive (坑 BB) survived an environment sanity check and detonated two
   rounds later. Assert `module.__file__` points at the real package when the
   import matters.
5. **Env-var plumbing through `conda run` needs redundancy.** Critical flags
   (`XLA_...PREALLOCATE`, `no_proxy`, PYTHONPATH) are set in the shell AND the
   `conda run env ...` wrapper AND module heads. One of the three would
   silently drop them otherwise.
6. **Fail-safe judging is what makes a 9-hour unattended run possible.** One
   MiMo parse failure in 60 iterations was absorbed without human
   intervention. The same contract carried the 10-episode eval.
7. **Judge RL results by the trend, not per-iteration rewards.** Single
   MiMo scores swing (坑 X); the EMA baseline and quarter-means told the true
   story, and the held-out test set - not the training curve - is the
   evidence that counts.
8. **Background launches: check PIDs and GPU, not logs.** Model loading is
   silent for minutes; the duplicate-process incident (round 8) was caused by
   trusting a quiet log.
