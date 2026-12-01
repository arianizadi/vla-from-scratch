# Lab notebook

Every number measured in this repository, in one place. Chapters cite this file; if a number is not
here, it was not measured here. All success rates are closed-loop on layouts the policy never saw
(evaluation seeds `1_000_000+`), one training seed per run, Wilson 95% intervals. Differences of a
few percent between single runs are noise.

Two machines were used. **Machine A** has one 24 GB GPU (RTX 4090). **Machine B** has 46 GB GPUs
(L40S) and 128 CPU cores. Machine A was unreliable; its runs died or hung several times and were
resumed from checkpoints.

Every run up to and including the section "`pick_target`, second round" was trained with a position
table computed in half precision (see the bug table), on both machines. The runs trained with the
corrected table are in the section "After the position fix" and nowhere else.

## Tasks and data

| | |
|---|---|
| Robot | Franka Panda in MuJoCo, 20 Hz control |
| Observations | `front` and `wrist` RGB cameras at 224x224, 8-D state (7 joint angles, gripper opening in [0, 1]) |
| Actions | 8-D absolute targets (7 joint positions, gripper command 1 = open, 0 = closed) |
| `pick_cube` | one red cube at a random pose, "pick up the red cube" |
| `pick_target` | 3 of 4 objects (red cube, green can, blue hex nut, yellow T block) at random poses, "pick up the \<object\>" |
| Success | the named object held 8 cm above its rest height for 10 control steps (0.5 s); episodes end at 200 steps |
| Demonstrations | scripted expert, about 66 steps each, failures discarded; seeds `0..` |
| Training windows | 1 past + current + 14 future low-dimensional steps, images at t-1 and t; 1500 `pick_target` demos give 98,841 windows |

### Datasets

Every frame of a demonstration starts one training window, so windows = frames.

| Name | Episodes | Windows | What is in it |
|---|---|---|---|
| `pick_cube_1k` | 1000 | 65,391 | one red cube |
| `pick_target_1500` | 1500 | 98,841 | 1500 layouts, one instruction each |
| `pick_target_4k` | 4000 | 263,289 | 4000 layouts, one instruction each |
| `pick_target_cf` | 1500 | 98,616 | 500 layouts, each demonstrated three times, once per object |
| `pick_target_cf4k` | 4000 | 263,552 | about 1333 layouts, each demonstrated once per object |
| `pick_target_cf_early` | 1500 | 158,616 | `pick_target_cf` with the windows that start in frames 0-7 present 6 times |
| `pick_target_4k_early` | 4000 | 423,289 | `pick_target_4k` with the windows that start in frames 0-7 present 6 times |
| `pick_target_4k_recover` | 4000 | 293,541 | same seeds as `pick_target_4k`; in 1505 episodes the object is moved once (during the reach or as the gripper closes) and the expert plans again |
| `pick_target_4k_rs` | 4000 | 241,318 | same seeds; every episode starts from a random gripper pose above the table |
| `pick_target_4k_rs_recover` | 4000 | 275,550 | random start poses, and the object is moved once in 1456 episodes |
| `pick_target_4k_rs_recover_early` | 4000 | 435,550 | `pick_target_4k_rs_recover` with the windows that start in frames 0-7 present 6 times |
| `pick_target_4k_hold` | 4000 | 267,075 | same seeds; every episode begins with one frame of the robot at rest |

How each was made (`sim/pickup/collect.py` options through `make_dataset.sh`): `*_cf*` with
`--targets_per_layout 3`; `*_recover` with `--disturb_prob 0.5`; `*_rs*` with `--random_start`;
`*_hold` with `--hold_steps 1`; `*_early` from the dataset named, with
`sim/pickup/boost_early_windows.py --max_frame 7 --repeat 5`.

Training budgets in passes over the data: 1M samples on `pick_target_1500` are 10.1 epochs, 3M are
30.4; 5M samples on `pick_target_4k` are 19.0 epochs; 1.5M on `pick_cube_1k` are 22.9.

## The scripted expert

| Measurement | Result |
|---|---|
| Expert through the evaluation loop, `pick_target`, 100 layouts (machine B) | 100/100, gripper closes 5 mm (median) from the object, 98% within 10 mm |
| Same on machine A | 99/100 |
| Expert spot check, `pick_cube` | 49/50 |

## Grasp tolerance

Expert with a fixed sideways offset added to its grasp point, random direction, 320 episodes per
offset. Measured on both machines with the same seeds:

Machine B (MuJoCo 4.0.1), the machine all second-round results come from:

| Offset | Cube | T block | Can | Hex nut | All |
|---|---|---|---|---|---|
| 0 mm | 100% | 100% | 100% | 100% | 100% |
| 5 mm | 97% | 100% | 99% | 99% | 99% |
| 10 mm | 99% | 100% | 94% | 97% | 98% |
| 15 mm | 95% | 100% | 76% | 93% | 91% |
| 20 mm | 93% | 98% | 29% | 70% | 72% |
| 25 mm | 73% | 89% | 15% | 31% | 52% |
| 30 mm | 32% | 76% | 3% | 15% | 32% |

Machine A (an earlier MuJoCo 4.0 build; the exact version was not recorded):

| Offset | Cube | T block | Can | Hex nut | All |
|---|---|---|---|---|---|
| 0 mm | 100% | 100% | 94% | 89% | 96% |
| 5 mm | 97% | 100% | 87% | 83% | 92% |
| 10 mm | 99% | 100% | 60% | 61% | 80% |
| 15 mm | 95% | 100% | 35% | 37% | 67% |
| 20 mm | 93% | 98% | 18% | 25% | 58% |
| 25 mm | 73% | 89% | 11% | 21% | 49% |
| 30 mm | 32% | 76% | 0% | 10% | 30% |

The cube and T block columns are identical on the two machines. The can and hex nut, whose
collision shapes are cylinders, are much easier to grasp on machine B. The simulator build is the
one known difference between the two; it has not been isolated as the cause.

## `pick_cube` (machine A)

| Policy | Demos | Training samples (epochs) | Final loss | Success | 95% CI |
|---|---|---|---|---|---|
| Diffusion policy + CLIP ViT-B/32, one pooled vector per image and one for the text, 245M | 200 | 300k (23) | 0.040 | 2/50 = 4% | 1-14% |
| Diffusion policy + small ViT from scratch, every patch a token, 36M (`dp_vit`) | 200 | 300k (23) | 0.091 | 15/50 = 30% | 19-44% |
| same | 1000 | 500k (8) | 0.084 | 20/50 = 40% | 28-54% |
| same | 1000 | 1.5M (23) | 0.058 | 37/50 = 74% | 60-84% |

Inference settings on the last row's checkpoint, 50 episodes each: default (8 actions executed per
chunk, 10 flow steps) 74%; 4 actions per chunk 84%; 15 actions per chunk 78%; 4 flow steps 86%; 25
flow steps 84%. All intervals overlap.

The pooled-CLIP policy scored 0/20 on its own training layouts: it ran a plausible
reach-descend-close-lift a few centimetres from the cube.

Open loop, on recorded samples (`open_loop_check.py`): the served policies reproduce the expert's
action chunks to within 0.01-0.04 rad per joint; copying the previous action is off by 0.05-0.2 rad.
The pooled-CLIP policy has the lowest training loss and the lowest open-loop error of the four.

## `pick_target`, first round (machine A)

| Policy | Demos | Samples (epochs) | Final loss | Success |
|---|---|---|---|---|
| `dp_vit`: ViT patch tokens, no language, 36M | 1500 | 1.0M (10) | 0.069 | 1/100 |
| `vla_qwen`: Qwen3-VL-2B, last 4 LLM layers + action head trained (306M of 2.2B), one conditioning vector | 1500 | 100k (1) | 0.087 | 0/50 |
| same run | 1500 | 200k (2) | 0.066 | 1/50 |
| same run | 1500 | 300k (3) | 0.039 | 6/50 |
| same run, final | 1500 | 400k (4) | 0.03-0.04 | 6/100 |
| `vla_custom`: 91M LLM -> 96M VLM -> 130M VLA, all trained here, one conditioning vector | 1500 | 1.0M (10) | ~0.03 | 0/100 |
| same architecture, VLM randomly initialised | 1500 | 1.0M (10) | ~0.03 | 1/100 |

The Qwen policy never lifted an object other than the named one in 150 episodes.

Where the gripper was when it first closed (same checkpoints, 100 episodes):

| Policy | Closed the gripper | Nearest object was the named one | Median miss to named | Median miss to nearest |
|---|---|---|---|---|
| `dp_vit`, no language | 100% | 32% | 185 mm | 110 mm |
| `vla_custom`, pretrained VLM | 100% | 33% | 175 mm | 89 mm |
| `vla_custom`, random-init VLM | 100% | 29% | 174 mm | 89 mm |

Chance for "nearest object was the named one" is 33%. All three closed at the right height (within
about 3 mm) around step 34-44, as the expert does.

## The from-scratch stages (machine A unless noted)

| Stage | Model | Data | Budget | Result |
|---|---|---|---|---|
| 1. Language model | 12 layers, 8 heads, 512 wide, vocabulary 49,280, 91.4M parameters | 61,000 DCLM-baseline web documents | 500k samples, batch 32, about 15 min at 550 samples/s | loss 6.3 -> 4.1, grammatical English. Machine B: final loss 4.15 |
| 2. VLM | stage 1 + ViT (224 px, patch 14, 256 wide, 6 layers) + linear projector, 96.5M | 40,000 captioned sim renders | 400k samples, about 15 min at 437 samples/s | loss 0.058; on 300 held-out scenes it lists the objects in left-to-right order 85% of the time (256/300) and names the leftmost object 95% (285/300) |
| 3. VLA | stage 2 + flow-matching action transformer, 130.0M, everything trainable | 1500 `pick_target` demos | 1.0M samples, about 1.7 h at 165 samples/s | 0/100 (see above) |

- Stage 1 trains on the end of each document: the tokenizer's published configuration truncates on
  the left, so of a document longer than 257 tokens the last 257 are kept.
- Stage 1 ran out of memory at batch 128: the float32 logits for 128 x 256 tokens over a 49,280-word
  vocabulary are 6.5 GB per tensor.
- Before the pixel-range fix (below) the stage-2 model scored 1/300 on exact ordering and 70/300 on
  the leftmost object. A teacher-forced check on that model gave the same loss with the right and
  with a mismatched image when images were fed as PIL (1.93 vs 1.89), and 0.10 vs 1.18 when fed as
  the unscaled uint8 tensors it was trained on.

## `pick_target`, second round (machine B)

All policies in this section are the patch-token policy: a flow-matching action transformer on the patch
tokens of a small ViT trained from scratch, 36.3M parameters (`dp_vit`, `dp_vit_reactive`). "Language"
adds the instruction as tokens and, with their embedding table (49,280 x 256), 12.6M parameters: 48.9M
(`dp_vit_lang`, `dp_vit_lang_reactive`). "History" =
frames t-1 and t, states t-1 and t, and the previous action as inputs. "No history" (`*_reactive`) =
one frame per camera, the current state, no previous action. Every evaluation is 100 unseen layouts,
8 actions executed per chunk, 10 flow steps, unless stated. "raw" = the trained weights, "EMA" = their
running average, saved by the same run.

**Slope**: least-squares slope of where the gripper first closed against where the named object was
(both table axes pooled). 1: it closes where the object is. 0: where it closes does not depend on the
scene. **Closed at the named object**: the object nearest the gripper when it first closed was the
named one (chance 33%).

Runs marked "position fix" were trained after the position-table bug (see the bug table) was fixed;
the others before. Evaluations always use the code a run was trained with. Runs on machine B save 10
checkpoints over their budget (`PICKUP_NUM_CHECKPOINTS=10`) and one more at the end, which is why the
tables below have a row every tenth of the budget and a row marked "final".

### Final checkpoints

| Policy | Demos | Samples | Success (raw / EMA) | Closed at the named object | Slope | Median miss to named | Best checkpoint |
|---|---|---|---|---|---|---|---|
| `dp_vit`: no language, history | 1500 | 1.0M | 0% / 0% | 31% / 37% | 0.11 / 0.17 | 207 / 198 mm | 3% (raw, 0.5M) |
| `dp_vit_lang`: language, history | 1500 | 1.0M | 3% / 2% | 35% / 29% | 0.13 / 0.04 | 158 / 176 mm | 3% (ema, 0.4M) |
| `dp_vit_reactive`: no language, no history | 1500 | 1.0M | 1% / 1% | 26% / 34% | 0.01 / 0.04 | 175 / 173 mm | 2% (ema, 0.1M) |
| `dp_vit_lang_reactive`: language, no history | 1500 | 1.0M | 3% / 5% | 49% / 41% | 0.29 / 0.18 | 127 / 139 mm | 5% (ema, 1.0M) |
| same | 1500 | 3.0M | 64% / 62% | 99% / 100% | 0.96 / 0.97 | 11 / 11 mm | 70% (ema, 3.0M) |
| same | 4000 | 5.0M | 83% / 85% | 100% / 100% | 0.98 / 0.98 | 7 / 7 mm | 86% (raw, 4.0M) |
| `dp_vit_lang`: language, history | 4000 | 3.0M (stopped) | 2% / 2% | 30% / 35% | 0.11 / 0.08 | 183 / 164 mm | 3% (raw, 2.0M) |

The three rows of `dp_vit_lang_reactive` differ only in the number of demonstrations and of training
samples. The learning-rate schedule (a cosine from 5e-4 down to 1e-5) is stretched over each run's own budget.

### Does the closing position depend on the scene?

All evaluations of a run pooled (22 evaluations of 100 layouts each; 12 for the last row).
Least-squares fit of where the gripper first closed against where the named object was, for each
table axis (x: away from the robot, y: sideways). A policy that closes where the named object is has
slope 1 and R² near 1.

| Run | Slope, x / y | R², x / y |
|---|---|---|
| `dp_vit_pt1500`: no language, history, 1M samples | 0.04 / 0.09 | 0.001 / 0.006 |
| `dp_vit_reactive_pt1500`: no language, no history, 1M samples | 0.00 / 0.01 | 0.000 / 0.000 |
| `dp_vit_lang_pt1500`: language, history, 1M samples | 0.05 / 0.06 | 0.002 / 0.003 |
| `dp_vit_lang_reactive_pt1500`: language, no history, 1M samples (its last checkpoints are at the start of the transition) | 0.03 / 0.15 | 0.001 / 0.021 |
| `dp_vit_lang_pt4k`: language, history, 4000 demonstrations, 3M samples | 0.08 / 0.04 | 0.004 / 0.002 |

### 4000 demonstrations, no history (`dp_vit_lang_reactive_pt4k`)

| Samples | Success (raw / EMA) | Closed at the named object | Slope | Median miss to named |
|---|---|---|---|---|
| 0.5M | 0% / 0% | 34% / 26% | 0.02 / -0.06 | 166 / 167 mm |
| 1.0M | 0% / 1% | 35% / 32% | 0.11 / 0.14 | 138 / 154 mm |
| 1.5M | 4% / 2% | 61% / 49% | 0.47 / 0.37 | 102 / 104 mm |
| 2.0M | 4% / 36% | 95% / 98% | 0.81 / 0.96 | 32 / 18 mm |
| 2.5M | 56% / 70% | 98% / 100% | 0.94 / 0.98 | 14 / 13 mm |
| 3.0M | 81% / 75% | 100% / 99% | 0.98 / 0.97 | 9 / 9 mm |
| 3.5M | 83% / 82% | 100% / 100% | 0.99 / 0.99 | 9 / 8 mm |
| 4.0M | 86% / 80% | 100% / 100% | 1.00 / 0.98 | 8 / 8 mm |
| 4.5M | 81% / 84% | 100% / 100% | 0.99 / 0.99 | 7 / 7 mm |
| 5.0M | 81% / 82% | 100% / 100% | 0.98 / 0.99 | 8 / 8 mm |
| 5.0M (final) | 83% / 85% | 100% / 100% | 0.98 / 0.98 | 7 / 7 mm |


Per object at 5.0M (EMA): can 26/28, cube 20/24, hex 24/25, tblock 15/23. No episode lifted an object other than the named one.

A second set of 100 layouts (seeds 1,000,100-1,000,199), same checkpoint: 83/100.

### 1500 demonstrations, no history, 3M samples (`dp_vit_lang_reactive_pt1500_3M`)

| Samples | Success (raw / EMA) | Closed at the named object | Slope | Median miss to named |
|---|---|---|---|---|
| 0.3M | 1% / 0% | 31% / 31% | 0.00 / 0.02 | 197 / 175 mm |
| 0.6M | 1% / 0% | 36% / 26% | 0.06 / 0.03 | 180 / 176 mm |
| 0.9M | 1% / 0% | 35% / 36% | 0.07 / 0.06 | 202 / 164 mm |
| 1.2M | 3% / 0% | 56% / 38% | 0.52 / 0.14 | 99 / 152 mm |
| 1.5M | 21% / 18% | 94% / 87% | 0.95 / 0.88 | 29 / 46 mm |
| 1.8M | 44% / 43% | 98% / 97% | 1.00 / 0.95 | 17 / 17 mm |
| 2.1M | 59% / 50% | 99% / 100% | 0.98 / 0.97 | 12 / 12 mm |
| 2.4M | 60% / 67% | 100% / 100% | 0.97 / 0.97 | 11 / 11 mm |
| 2.7M | 63% / 62% | 100% / 100% | 0.98 / 0.97 | 11 / 11 mm |
| 3.0M | 62% / 70% | 100% / 100% | 0.99 / 0.99 | 10 / 11 mm |
| 3.0M (final) | 64% / 62% | 99% / 100% | 0.96 / 0.97 | 11 / 11 mm |


### 1500 demonstrations, no history, 1M samples (`dp_vit_lang_reactive_pt1500`)

| Samples | Success (raw / EMA) | Closed at the named object | Slope | Median miss to named |
|---|---|---|---|---|
| 0.2M | 0% / 0% | 29% / 30% | -0.01 / -0.00 | 177 / 167 mm |
| 0.4M | 1% / 0% | 37% / 31% | 0.11 / -0.05 | 174 / 163 mm |
| 0.6M | 1% / 1% | 33% / 38% | 0.10 / 0.09 | 162 / 159 mm |
| 0.8M | 2% / 4% | 45% / 44% | 0.36 / 0.24 | 121 / 141 mm |
| 1.0M | 0% / 1% | 49% / 46% | 0.19 / 0.19 | 134 / 131 mm |
| 1.0M (final) | 3% / 5% | 49% / 41% | 0.29 / 0.18 | 127 / 139 mm |


### 4000 demonstrations, with history (`dp_vit_lang_pt4k`)

| Samples | Success (raw / EMA) | Closed at the named object | Slope | Median miss to named |
|---|---|---|---|---|
| 0.5M | 0% / 0% | 30% / 34% | -0.06 / -0.05 | 240 / 178 mm |
| 1.0M | 1% / 1% | 31% / 32% | 0.03 / 0.04 | 185 / 187 mm |
| 1.5M | 1% / 1% | 33% / 33% | 0.10 / 0.07 | 184 / 173 mm |
| 2.0M | 3% / 1% | 34% / 26% | 0.11 / 0.06 | 169 / 177 mm |
| 2.5M | 1% / 1% | 32% / 30% | 0.06 / 0.03 | 183 / 186 mm |
| 3.0M | 2% / 2% | 30% / 35% | 0.11 / 0.08 | 183 / 164 mm |


The run was stopped at 3.0M samples.

### What the history policy depends on

Same checkpoint throughout (2.5M samples, EMA), 100 layouts each:

| Condition | Success | Closed at the named object | Median miss to named |
|---|---|---|---|
| as served: the previous action sent with the first query is the hold command | 1/100 | 30% | 186 mm |
| the previous action sent with the first query is the expert's first command | 22/100 | 97% | 25 mm |
| the expert drives the first 10 steps, then the policy takes over | 77/100 | 100% | 12 mm |

In a training window that starts at the first frame of a demonstration there is no previous action;
the slot is filled with a copy of the first action, which is the expert's first command. When the
policy is served, the slot holds the command the robot is actually under before it moves (hold).

### What the no-history policy depends on

`dp_vit_lang_reactive_pt4k` at 5.0M samples (EMA), 100 layouts each:

| Condition | Success | Closed at the named object | Median miss to named | |
|---|---|---|---|---|
| as trained | 85/100 | 100% | 7 mm | |
| the first frame's images are sent for the whole episode | 1/100 | 99% | 17 mm | |
| the expert drives the first 10 steps toward another object, then the policy takes over | 12/100 | 74% | 64 mm | closed at the object the expert was heading for: 16/100 |
| the expert drives the first 25 steps toward another object, then the policy takes over | 0/100 | 0% | 209 mm | closed at the object the expert was heading for: 100/100 |

### Disturbances

The named object is moved once per episode, 80 mm in a random direction unless stated, and turned by up to 0.5 rad (`eval.py --disturb`). `dp_vit_lang_reactive_pt4k` at 5.0M samples (EMA); it was trained on demonstrations in which nothing moves. Counts are over the episodes in which the object could be moved (a free place existed).

| The object is moved | Success | Gripper closed, median distance from the old place | from the new place | Second grasp attempt |
|---|---|---|---|---|
| at step 10 of the reach | 9/100 | 39 mm | 49 mm | 43/100 |
| at step 20 | 0/96 | 8 mm | 78 mm | 31/96 |
| at step 30 | 0/99 | 7 mm | 81 mm | 28/99 |
| at step 20, by 40 mm | 1/17 | 18 mm | 35 mm | 9/17 |
| at step 20, by 120 mm | 0/99 | 9 mm | 116 mm | 35/99 |
| at the moment the gripper first closes | 1/99 | - | - | 29/99 |

The expert closes the gripper around step 40. The scripted expert under the same disturbances is
in the section after the position fix (100 layouts per condition): with its one plan per episode it
fails as the policy does; planning again it succeeds every time.

### Inference settings

`dp_vit_lang_reactive_pt4k` at 5.0M samples (EMA). Each cell is 100 layouts; where two numbers are given the second is the second set of 100 layouts.

| Flow steps (8 actions executed per chunk) | Success | Median latency per chunk |
|---|---|---|
| 1 | 61/100 | 21 ms |
| 2 | 89/100, 90/100 | 25 ms |
| 4 | 88/100, 86/100 | 32 ms |
| 10 | 85/100, 83/100 | 71 ms |
| 20 | 79/100 | 87 ms |

| Actions executed per chunk (10 flow steps) | Success | T block | With the same starting noise for every chunk of an episode |
|---|---|---|---|
| 2 | 76/100 | 8/23 | 39/100 |
| 4 | 84/100 | 11/23 | 55/100 |
| 8 | 85/100 | 15/23 | 80/100 |
| 15 (the whole chunk) | 84/100 | 16/23 | - |

Latencies were measured while the same GPU was training another model.

### The failures that remain

`dp_vit_lang_reactive_pt4k`, checkpoints from 3.0M samples on (raw and EMA, 12 evaluations of 100 layouts pooled):

| Object | Success | Median miss, successes | Median miss, failures | Median yaw error, successes | Median yaw error, failures | Median height above the grasp point at closing, failures |
|---|---|---|---|---|---|---|
| green can | 311/336 = 93% | 5 mm | 12 mm | - | - | 3 mm |
| blue hex nut | 283/300 = 94% | 7 mm | 30 mm | - | - | -0 mm |
| red cube | 236/288 = 82% | 8 mm | 16 mm | 20 deg | 32 deg | -1 mm |
| yellow T block | 153/276 = 55% | 9 mm | 15 mm | 35 deg | 64 deg | 9 mm |

Yaw error is measured against the grasp the expert uses (cube: any of four, T block: across the stem,
either way round). The can and the hex nut can be grasped at any yaw.

### Single cube (`pick_cube`, 1000 demonstrations, 1.5M samples)

No history (`dp_vit_lang_reactive_cube1k`):

| Samples | Success (raw / EMA) | Closed at the named object | Slope | Median miss to named |
|---|---|---|---|---|
| 0.1M | 3% / 8% | 100% / 100% | 0.62 / 0.70 | 91 / 54 mm |
| 0.3M | 13% / 54% | 100% / 100% | 0.96 / 0.94 | 40 / 16 mm |
| 0.4M | 46% / 70% | 100% / 100% | 0.94 / 0.99 | 16 / 11 mm |
| 0.6M | 89% / 84% | 100% / 100% | 0.98 / 0.99 | 11 / 9 mm |
| 0.7M | 83% / 94% | 100% / 100% | 1.00 / 0.99 | 10 / 8 mm |
| 0.9M | 77% / 94% | 100% / 100% | 1.00 / 0.99 | 10 / 7 mm |
| 1.0M | 94% / 97% | 100% / 100% | 1.00 / 1.00 | 6 / 7 mm |
| 1.2M | 96% / 94% | 100% / 100% | 1.00 / 0.99 | 6 / 7 mm |
| 1.3M | 94% / 95% | 100% / 100% | 1.00 / 1.00 | 6 / 6 mm |
| 1.5M | 91% / 91% | 100% / 100% | 0.99 / 1.00 | 7 / 6 mm |
| 1.50M (final) | 95% / 91% | 100% / 100% | 1.00 / 0.99 | 7 / 6 mm |


With history (`dp_vit_cube1k`, no language input; the task has one instruction). The two runs differ
in more than history: this one has no instruction tokens and is fed pixels in 0-255 where the other
gets them scaled. Trained again after the position fix it ends at 96% / 98% (section "Single cube
with history, after the fix"), so what held it at 62-70% here was the position table, in which its 16
action-step tokens shared 4 positions, not history:

| Samples | Success (raw / EMA) | Closed at the named object | Slope | Median miss to named |
|---|---|---|---|---|
| 0.1M | 4% / 7% | 100% / 100% | 0.86 / 0.57 | 74 / 89 mm |
| 0.3M | 11% / 38% | 100% / 100% | 0.93 / 1.00 | 40 / 24 mm |
| 0.4M | 12% / 52% | 100% / 100% | 1.07 / 1.03 | 31 / 16 mm |
| 0.6M | 57% / 45% | 100% / 100% | 1.04 / 1.04 | 16 / 16 mm |
| 0.7M | 62% / 59% | 100% / 100% | 1.00 / 1.04 | 14 / 14 mm |
| 0.9M | 73% / 56% | 100% / 100% | 1.04 / 1.04 | 13 / 15 mm |
| 1.0M | 59% / 63% | 100% / 100% | 1.03 / 1.03 | 14 / 14 mm |
| 1.2M | 65% / 68% | 100% / 100% | 1.04 / 1.04 | 12 / 14 mm |
| 1.3M | 62% / 64% | 100% / 100% | 1.04 / 1.03 | 14 / 13 mm |
| 1.5M | 66% / 69% | 100% / 100% | 1.03 / 1.04 | 12 / 13 mm |
| 1.50M (final) | 62% / 70% | 100% / 100% | 1.03 / 1.03 | 14 / 14 mm |


### Which demonstrations (1500 episodes, 1M samples)

`dp_vit_lang_reactive` throughout. "Every object named": 500 layouts, each demonstrated three times,
once per object. "Early windows repeated": the windows that start in frames 0-7 of each demonstration
are in the training set 6 times instead of once (45% of all windows).

| Data | Success (raw / EMA) | Closed at the named object | Slope | Median miss to named | Best checkpoint |
|---|---|---|---|---|---|
| one instruction per layout (1500 layouts) | 3% / 5% | 49% / 41% | 0.29 / 0.18 | 127 / 139 mm | 5% (ema, 1.0M) |
| every object named | 0% / 1% | 32% / 28% | 0.04 / -0.10 | 151 / 188 mm | 3% (raw, 0.9M) |
| every object named, early windows repeated | 8% / 15% | 52% / 58% | 0.27 / 0.32 | 113 / 110 mm | 15% (ema, 1.0M) |

### First action chunk, open loop

Open-loop test of the first action chunk (15 steps) from the first frame of an episode; the chunk is
not executed. `dp_vit_lang_reactive_pt1500` (1500 demonstrations, the 1M-sample run) at 0.9M samples,
trained weights, 60 layouts per column: seeds 0-59, which are in its demonstrations, and seeds
1,000,000-1,000,059, which are not. The end point of a chunk is the gripper position that its last
joint target gives by forward kinematics. A chunk "heads for" the object whose direction from the
start pose is closest to the chunk's direction of travel in the table plane.

| | Training layouts | Unseen layouts |
|---|---|---|
| Expert's chunk heads for the named object | 100% | 100% |
| Policy's chunk heads for the named object | 35% | 48% |
| With another object of the layout named instead, the policy's chunk heads for that one | 42% | 43% |
| Distance between the policy's and the expert's chunk end point (median) | 12.1 cm | 11.2 cm |
| Distance between the policy's end points for the two instructions, one draw each (median) | 10.9 cm | 10.8 cm |

The expert moves the gripper 30 cm in that chunk. The policy without a language input
(`dp_vit_reactive_pt1500`, final checkpoint) gives the same picture: 32-42% heading for the named
object, end points 12.9 cm from the expert's.

### From-scratch stages on machine B

Language model final loss 4.15. VLM final loss 0.058; held-out captioning check 249/300 = 83% exact
ordering and 279/300 = 93% leftmost object. Both were trained before the position fix. The language
model's sequences are 256 tokens long: no two of its positions were merged (the old table rounded
their angles to 8 significant bits). The VLM's are 320 tokens long, and positions above 256 were merged
in pairs.
The VLM retrained after the fix (same data and budget): final loss 0.059, captioning check 267/300 =
89% exact ordering and 286/300 = 95% leftmost object.

## After the position fix (machine B)

Everything in this section was trained with the rotary position table computed in float32 (see the
bug table). Same policy as above unless stated (`dp_vit_lang_reactive`: patch tokens, instruction
tokens, no history), 4000 demonstrations, 5M samples, 100 unseen layouts per evaluation.

### The same run before and after the fix

Trained weights (the run after the fix did not save averaged weights). Before: `dp_vit_lang_reactive_pt4k`. After: `dp_vit_lang_reactive_pt4k_posfix`.

| Samples | Success before / after | Closed at the named object | Slope | Median miss to named |
|---|---|---|---|---|
| 0.5M | 0% / 0% | 34% / 36% | 0.02 / 0.03 | 166 / 177 mm |
| 1.0M | 0% / 8% | 35% / 65% | 0.11 / 0.58 | 138 / 80 mm |
| 1.5M | 4% / 58% | 61% / 98% | 0.47 / 0.94 | 102 / 14 mm |
| 2.0M | 4% / 40% | 95% / 98% | 0.81 / 0.97 | 32 / 16 mm |
| 2.5M | 56% / 77% | 98% / 99% | 0.94 / 0.90 | 14 / 10 mm |
| 3.0M | 81% / 90% | 100% / 99% | 0.98 / 0.96 | 9 / 7 mm |
| 3.5M | 83% / 88% | 100% / 100% | 0.99 / 0.98 | 9 / 6 mm |
| 4.0M | 86% / 94% | 100% / 100% | 1.00 / 0.99 | 8 / 5 mm |
| 4.5M | 81% / 92% | 100% / 100% | 0.99 / 0.99 | 7 / 6 mm |
| 5.0M | 83% / 93% | 100% / 99% | 0.98 / 0.98 | 7 / 6 mm |

Per object at the final checkpoint, before / after: can 26/28 / 25/28, cube 18/24 / 23/24, hex 24/25 / 25/25, tblock 15/23 / 20/23.

### What the demonstrations contain

Success with trained / averaged weights (a dash where a run did not save averaged weights), at fixed points of training.

| Demonstrations | 0.5M | 1.0M | 1.5M | 2.0M | 3.0M | 4.0M | 5.0M | Best checkpoint |
|---|---|---|---|---|---|---|---|---|
| one instruction per layout (`pick_target_4k`) | 0% / - | 8% / - | 58% / - | 40% / - | 90% / - | 94% / - | 93% / - | 94% (raw, 4.0M) |
| early windows repeated (`pick_target_4k_early`) | 1% / - | 5% / - | 76% / - | 73% / - | 96% / - | 96% / - | 96% / - | 97% (raw, 5.0M) |
| every object named (`pick_target_cf4k`) | 1% / 2% | 41% / 38% | 74% / 80% | 73% / 84% | 91% / 89% | 89% / 91% | 91% / 89% | 93% (raw, 3.5M) |
| recoveries (`pick_target_4k_recover`) | 0% / 12% | 38% / 79% | 79% / 80% | 85% / 87% | 83% / 85% | 86% / 88% | 89% / 84% | 92% (ema, 4.5M) |
| random starts (`pick_target_4k_rs`) | 0% / 1% | 56% / 76% | 57% / 79% | 71% / 84% | 94% / 98% | 98% / 98% | 98% / 98% | 99% (ema, 5.0M) |
| random starts and recoveries (`pick_target_4k_rs_recover`) | 12% / 54% | 68% / 86% | 86% / 91% | 93% / 84% | 90% / 93% | 93% / 89% | 94% / 94% | 94% (raw, 4.5M) |
| random starts, recoveries, early windows repeated (`pick_target_4k_rs_recover_early`) | 5% / 13% | 58% / 60% | 49% / 82% | 84% / 84% | 80% / 83% | 85% / 87% | 87% / 86% | 87% (ema, 2.5M) |

Closed at the named object and slope at the same points (trained weights, or averaged where only those exist):

| Demonstrations | 0.5M | 1.0M | 1.5M | 2.0M | 3.0M |
|---|---|---|---|---|---|
| one instruction per layout (`pick_target_4k`) | 36%, 0.03 | 65%, 0.58 | 98%, 0.94 | 98%, 0.97 | 99%, 0.96 |
| early windows repeated (`pick_target_4k_early`) | 58%, 0.49 | 99%, 0.93 | 100%, 1.00 | 100%, 1.02 | 99%, 1.01 |
| every object named (`pick_target_cf4k`) | 30%, -0.04 | 98%, 1.02 | 99%, 0.98 | 99%, 0.99 | 100%, 1.00 |
| recoveries (`pick_target_4k_recover`) | 33%, 0.11 | 81%, 0.96 | 100%, 0.97 | 100%, 1.00 | 100%, 0.99 |
| random starts (`pick_target_4k_rs`) | 46%, 0.18 | 91%, 0.81 | 96%, 0.94 | 87%, 0.84 | 98%, 0.95 |
| random starts and recoveries (`pick_target_4k_rs_recover`) | 50%, 1.00 | 100%, 1.02 | 100%, 1.00 | 100%, 1.00 | 100%, 0.99 |
| random starts, recoveries, early windows repeated (`pick_target_4k_rs_recover_early`) | 56%, 0.56 | 93%, 0.95 | 97%, 1.00 | 100%, 0.98 | 100%, 1.00 |

Success by object, pooled over each finished run's last three checkpoints (trained and, where saved, averaged weights):

| Demonstrations | Can | Cube | Hex nut | T block |
|---|---|---|---|---|
| before the fix, one instruction per layout | 156/168 = 93% | 122/144 = 85% | 144/150 = 96% | 74/138 = 54% |
| one instruction per layout | 76/84 = 90% | 68/72 = 94% | 74/75 = 99% | 60/69 = 87% |
| early windows repeated | 79/84 = 94% | 72/72 = 100% | 72/75 = 96% | 64/69 = 93% |
| every object named | 164/168 = 98% | 138/144 = 96% | 148/150 = 99% | 88/138 = 64% |
| recoveries | 130/168 = 77% | 141/144 = 98% | 144/150 = 96% | 109/138 = 79% |
| random starts | 168/168 = 100% | 144/144 = 100% | 149/150 = 99% | 127/138 = 92% |
| random starts and recoveries | 163/168 = 97% | 138/144 = 96% | 146/150 = 97% | 106/138 = 77% |
| random starts, recoveries, early windows repeated | 115/168 = 68% | 126/144 = 88% | 147/150 = 98% | 123/138 = 89% |

### How each policy copes outside the conditions it was trained in

Final checkpoint of each run (averaged weights where the run saved them), 100 layouts per cell. The object is moved 80 mm; counts are over the episodes in which it could be moved.

| Demonstrations | Standard | Second set of layouts | Random start | Moved at step 10 | Moved at step 20 | Moved at step 30 | Moved at the grasp | Random start, moved at step 20 | Random start, moved at the grasp |
|---|---|---|---|---|---|---|---|---|---|
| before the fix, plain demonstrations | 85/100 | 83/100 | 6/100 | 9/100 | 0/96 | 0/99 | 1/99 (29 retried) | 0/98 | 0/98 (41 retried) |
| one instruction per layout | 93/100 | 96/100 | 9/100 | 12/100 | 0/97 | 0/100 | 0/100 (8 retried) | 0/99 | 0/99 (2 retried) |
| early windows repeated | 96/100 | 100/100 | 9/100 | 10/100 | 0/100 | 0/100 | 0/100 (3 retried) | 0/100 | 0/100 (7 retried) |
| every object named | 89/100 | 93/100 | 10/100 | 18/100 | 0/96 | 0/100 | 0/100 (29 retried) | 0/99 | 0/99 (31 retried) |
| recoveries | 84/100 | 93/100 | 68/100 | 88/100 | 79/96 | 85/100 | 78/99 (99 retried) | 70/100 | 65/81 (78 retried) |
| random starts | 98/100 | 97/100 | 97/100 | 94/100 | 50/98 | 0/100 | 0/100 (2 retried) | 15/99 | 0/100 (1 retried) |
| random starts and recoveries | 94/100 | 87/100 | 91/100 | 92/100 | 89/98 | 94/100 | 89/100 (100 retried) | 90/98 | 89/100 (99 retried) |
| random starts, recoveries, early windows repeated | 86/100 | 74/100 | 85/100 | 73/99 | 76/97 | 81/100 | 77/100 (99 retried) | 75/97 | 68/100 (99 retried) |

The scripted expert under the same conditions, 100 layouts each:

| Expert | Standard | Random start | Moved at step 10 | Moved at step 20 | Moved at step 30 | Moved at the grasp | Random start, moved at step 20 | Random start, moved at the grasp |
|---|---|---|---|---|---|---|---|---|
| one plan per episode | 100/100 | 100/100 | 0/100 | 0/99 | 0/100 | 0/100 | | |
| plans again | 100/100 | 100/100 | 100/100 | 96/96 | 100/100 | 100/100 | 98/98 | 100/100 |

What the same policies depend on:

| Demonstrations | Cameras frozen on the first frame | Expert drives 10 steps toward another object | Expert drives 25 steps toward another object | 2 flow steps |
|---|---|---|---|---|
| before the fix, plain demonstrations | 1/100 (at the named object 99%) | 12/100 (closed at the other object 16/100) | 0/100 (closed at the other object 100/100) | 89/100 |
| one instruction per layout | 1/100 (at the named object 94%) | 18/100 (closed at the other object 24/100) | 0/100 (closed at the other object 100/100) | 94/100 |
| early windows repeated | 0/100 (at the named object 70%) | 16/100 (closed at the other object 28/100) | 0/100 (closed at the other object 100/100) | 77/100 |
| every object named | 4/100 (at the named object 86%) | 20/100 (closed at the other object 22/100) | 0/100 (closed at the other object 100/100) | 77/100 |
| recoveries | 0/100 (at the named object 3%) | 79/100 (closed at the other object 1/97) | 56/100 (closed at the other object 28/80) | 84/100 |
| random starts | 5/100 (at the named object 98%) | 98/100 (closed at the other object 0/100) | 14/100 (closed at the other object 57/98) | 98/100 |
| random starts and recoveries | 0/100 (at the named object 0%) | 89/100 (closed at the other object 0/99) | 89/100 (closed at the other object 3/100) | 94/100 |
| random starts, recoveries, early windows repeated | 0/100 (at the named object 1%) | 78/100 (closed at the other object 0/100) | 72/100 (closed at the other object 15/100) | 74/100 |

### A second seed, with and without the fix

The plain run again with other seeds for the data order and the initial weights (`--data.seed 43 --hparams.seed 43`): once with the position table in float32 (`dp_vit_lang_reactive_pt4k_seed43_posfix`) and once with the half-precision table of the runs before the fix (`--model.transformer.positional_embedding_type rotary_legacy_autocast`, `dp_vit_lang_reactive_pt4k_seed43_legacy`). Everything else is the code after the fix. Trained / averaged weights.

| Samples | Success, old table | Success, fixed table | Closed at the named object, old | fixed | Slope, old | fixed |
|---|---|---|---|---|---|---|
| 0.5M | 1% / 2% | 0% / 1% | 37% / 31% | 25% / 36% | 0.03 / -0.05 | -0.06 / 0.01 |
| 1.0M | 3% / 2% | 2% / 6% | 44% / 39% | 83% / 72% | 0.25 / 0.15 | 0.77 / 0.72 |
| 1.5M | 43% / 46% | 46% / 58% | 97% / 100% | 98% / 100% | 0.92 / 0.98 | 0.90 / 0.98 |
| 2.0M | 58% / 74% | 71% / 87% | 99% / 100% | 99% / 100% | 0.94 / 0.99 | 0.97 / 0.99 |
| 2.5M | 81% / 80% | 88% / 92% | 100% / 100% | 100% / 100% | 1.00 / 0.98 | 0.99 / 0.98 |
| 3.0M | 84% / 85% | 92% / 88% | 100% / 99% | 100% / 100% | 0.98 / 0.99 | 0.98 / 0.99 |
| 3.5M | 91% / 90% | 94% / 93% | 100% / 99% | 100% / 100% | 0.98 / 0.98 | 0.98 / 0.99 |
| 4.0M | 93% / 91% | 91% / 94% | 100% / 100% | 100% / 100% | 0.99 / 0.99 | 0.99 / 0.99 |
| 4.5M | 90% / 93% | 93% / 95% | 99% / 100% | 100% / 100% | 0.97 / 0.98 | 0.99 / 0.99 |
| 5.0M | 90% / 89% | 96% / 96% | 100% / 100% | 100% / 100% | 0.99 / 0.99 | 0.99 / 0.99 |

The four runs side by side, final checkpoint, trained weights (averaged weights in brackets where saved):

| Seeds | Old table | Fixed table |
|---|---|---|
| first pair | 83/100 (85/100) | 93/100 |
| second pair (seed 43) | 90/100 (89/100) | 96/100 (96/100) |

The first pair's old-table run was trained from the code as it was before the fix. The second pair was trained from one version of the code and differs in the table alone.


### History, on demonstrations that begin with a hold frame (`dp_vit_lang_pt4k_hold_posfix`)

| Samples | Success (raw / EMA) | Closed at the named object | Slope | Median miss to named |
|---|---|---|---|---|
| 0.5M | 0% / 2% | 35% / 41% | 0.09 / 0.09 | 148 / 152 mm |
| 1.0M | 2% / 1% | 34% / 30% | -0.06 / 0.03 | 156 / 163 mm |
| 1.5M | 1% / 1% | 34% / 34% | -0.02 / -0.04 | 159 / 157 mm |
| 2.0M | 1% / 1% | 41% / 32% | 0.11 / -0.06 | 141 / 152 mm |
| 2.5M | 2% / 2% | 43% / 38% | 0.12 / 0.06 | 149 / 151 mm |
| 3.0M | 1% / 0% | 31% / 39% | -0.11 / -0.02 | 181 / 168 mm |
| 3.5M | 0% / 1% | 36% / 35% | 0.07 / 0.05 | 148 / 143 mm |
| 4.0M | 2% / 4% | 37% / 32% | -0.04 / -0.00 | 174 / 160 mm |
| 4.5M | 0% / 1% | 28% / 35% | -0.07 / -0.01 | 175 / 170 mm |
| 5.0M | 0% / 0% | 30% / 35% | 0.10 / 0.06 | 160 / 159 mm |
| 5.0M (final) | 0% / 4% | 34% / 35% | 0.01 / 0.12 | 147 / 145 mm |


### Single cube with history, after the fix (`dp_vit_cube1k_posfix`)

Before the fix the same configuration ended at 62% / 70% (table above).

| Samples | Success (raw / EMA) | Closed at the named object | Slope | Median miss to named |
|---|---|---|---|---|
| 0.15M | 1% / 2% | 91% / 89% | 0.22 / 0.08 | 117 / 164 mm |
| 0.30M | 30% / 37% | 99% / 100% | 0.93 / 0.96 | 27 / 23 mm |
| 0.45M | 29% / 65% | 100% / 100% | 1.01 / 0.98 | 23 / 15 mm |
| 0.60M | 52% / 86% | 100% / 100% | 0.98 / 1.00 | 20 / 12 mm |
| 0.75M | 89% / 87% | 100% / 100% | 0.99 / 0.99 | 9 / 10 mm |
| 0.89M | 92% / 91% | 100% / 100% | 0.98 / 0.99 | 9 / 8 mm |
| 1.0M | 93% / 93% | 100% / 100% | 0.99 / 0.99 | 9 / 8 mm |
| 1.2M | 96% / 97% | 100% / 100% | 0.99 / 0.98 | 7 / 7 mm |
| 1.3M | 98% / 97% | 100% / 100% | 0.99 / 0.99 | 7 / 6 mm |
| 1.5M | 99% / 98% | 100% / 100% | 0.99 / 1.00 | 7 / 6 mm |
| 1.5M (final) | 96% / 98% | 100% / 100% | 0.99 / 0.99 | 8 / 7 mm |


### Single cube without history, after the fix (`dp_vit_lang_reactive_cube1k_posfix`)

| Samples | Success (raw) | Closed at the named object | Slope | Median miss to named |
|---|---|---|---|---|
| 0.15M | 1% | 100% | 0.68 | 77 mm |
| 0.30M | 28% | 100% | 1.00 | 29 mm |
| 0.45M | 12% | 100% | 1.05 | 26 mm |
| 0.60M | 70% | 100% | 0.97 | 13 mm |
| 0.75M | 90% | 100% | 1.01 | 9 mm |
| 0.89M | 81% | 100% | 0.97 | 11 mm |
| 1.0M | 94% | 100% | 1.00 | 5 mm |
| 1.2M | 96% | 100% | 0.99 | 6 mm |
| 1.3M | 96% | 100% | 0.99 | 6 mm |
| 1.5M | 97% | 100% | 0.99 | 6 mm |
| 1.5M (final) | 91% | 100% | 0.99 | 6 mm |


### From-scratch VLA, every token, no history (`vla_custom_tokens_reactive`, 130M parameters, 3M samples)

Backbone pretrained on captions (stage 2, retrained with the fix):

| Samples | Success (raw / EMA) | Closed at the named object | Slope | Median miss to named |
|---|---|---|---|---|
| 0.25M | 5% / 43% | 81% / 97% | 0.87 / 0.97 | 64 / 21 mm |
| 0.5M | 31% / 50% | 99% / 100% | 0.95 / 1.01 | 29 / 19 mm |
| 0.75M | 30% / 60% | 100% / 100% | 1.02 / 0.98 | 22 / 15 mm |
| 1.0M | 73% / 62% | 99% / 99% | 0.98 / 0.99 | 13 / 13 mm |
| 1.2M | 64% / 82% | 100% / 100% | 1.00 / 0.99 | 13 / 10 mm |
| 1.5M | 74% / 83% | 100% / 100% | 1.02 / 0.99 | 12 / 9 mm |
| 1.7M | 79% / 88% | 100% / 100% | 0.97 / 0.99 | 9 / 8 mm |
| 2.0M | 81% / 88% | 100% / 100% | 0.98 / 0.99 | 7 / 8 mm |
| 2.2M | 87% / 90% | 100% / 100% | 0.99 / 0.99 | 8 / 8 mm |
| 2.5M | 84% / 88% | 100% / 100% | 0.99 / 0.99 | 7 / 7 mm |
| 2.7M | 88% / 85% | 100% / 100% | 0.99 / 0.99 | 7 / 7 mm |
| 3.0M | 88% / 86% | 100% / 100% | 0.99 / 1.00 | 7 / 7 mm |
| 3.0M (final) | 86% / 87% | 100% / 100% | 0.99 / 0.99 | 7 / 6 mm |


The same architecture with a randomly initialised backbone:

| Samples | Success (raw / EMA) | Closed at the named object | Slope | Median miss to named |
|---|---|---|---|---|
| 0.25M | 0% / 0% | 33% / 28% | -0.09 / -0.04 | 177 / 184 mm |
| 0.5M | 0% / 1% | 39% / 33% | 0.04 / 0.09 | 178 / 159 mm |
| 0.75M | 0% / 3% | 44% / 37% | 0.32 / 0.06 | 160 / 151 mm |
| 1.0M | 9% / 4% | 84% / 68% | 0.87 / 0.73 | 60 / 77 mm |
| 1.2M | 28% / 36% | 95% / 95% | 0.92 / 0.92 | 28 / 22 mm |
| 1.5M | 42% / 53% | 98% / 97% | 0.95 / 0.95 | 17 / 17 mm |
| 1.7M | 66% / 59% | 100% / 99% | 0.99 / 1.01 | 11 / 15 mm |
| 2.0M | 69% / 81% | 100% / 100% | 1.02 / 1.00 | 13 / 11 mm |
| 2.2M | 83% / 75% | 100% / 100% | 1.01 / 0.99 | 9 / 9 mm |
| 2.5M | 77% / 80% | 99% / 100% | 0.96 / 0.99 | 9 / 9 mm |
| 2.7M | 78% / 77% | 99% / 100% | 0.99 / 1.00 | 10 / 8 mm |
| 3.0M | 79% / 85% | 100% / 100% | 1.00 / 0.99 | 10 / 9 mm |
| 3.0M (final) | 75% / 85% | 100% / 100% | 1.01 / 1.00 | 9 / 10 mm |


### Qwen3-VL-2B backbone

One action-token vector, with history, 1500 demonstrations, on machine B (`vla_qwen_pt1500`: a second run of the first-round recipe, whose machine A run is in the first-round table; trained before the fix, but its action head has 20 tokens and was not affected):

| Samples | Success (raw) | Closed at the named object | Slope | Median miss to named |
|---|---|---|---|---|
| 0.10M | 1% | 33% | 0.04 | 175 mm |
| 0.20M | 3% | 60% | 0.53 | 105 mm |
| 0.30M | 2% | 60% | 0.62 | 98 mm |
| 0.40M | 5% | 71% | 0.68 | 83 mm |


Every token, no history, 4000 demonstrations, 0.5M samples (`vla_qwen_tokens_reactive_pt4k_posfix`):

| Samples | Success (raw / EMA) | Closed at the named object | Slope | Median miss to named |
|---|---|---|---|---|
| 0.05M | 1% / 1% | 40% / 35% | 0.26 / 0.08 | 159 / 149 mm |
| 0.10M | 6% / 12% | 71% / 80% | 0.76 / 0.83 | 94 / 73 mm |
| 0.15M | 9% / 29% | 89% / 97% | 0.89 / 0.98 | 55 / 32 mm |
| 0.20M | 30% / 36% | 98% / 99% | 0.96 / 1.01 | 27 / 25 mm |
| 0.25M | 32% / 45% | 99% / 98% | 1.06 / 0.96 | 27 / 20 mm |
| 0.30M | 51% / 54% | 99% / 100% | 1.02 / 1.00 | 17 / 17 mm |
| 0.35M | 46% / 64% | 100% / 100% | 0.99 / 1.00 | 19 / 15 mm |
| 0.40M | 68% / 63% | 99% / 100% | 0.97 / 0.99 | 15 / 16 mm |
| 0.5M | 57% / 65% | 100% / 100% | 1.00 / 0.99 | 16 / 13 mm |
| 0.5M (final) | 70% / 72% | 98% / 99% | 0.95 / 0.99 | 15 / 14 mm |


## Toward flower trimming (machine B)

The ladder of `tutorial/roadmap.md` (Phase 4): each step adds one property of the final task. Same policy
and recipe as the runs above unless stated: `dp_vit_lang_reactive`, 4000 demonstrations with random start
poses and recoveries (`--random_start --disturb_prob 0.5`), 5M samples, 100 unseen layouts per
evaluation, final checkpoint, trained / averaged weights where both are given. "Closed at the named
object" is the share of first closes nearest the named object.

**Physics change (after the runs of steps 1-5 above).** An audit of every contact found the arm sinking
into solid things: with MuJoCo's default soft contacts (time constant 0.02 s) the position-controlled arm
pressed the hand 11 mm into the table and a finger 24 mm into a flower, and after a cut the top part slid
down through its own base stem (the two stem pieces were excluded from colliding with each other so that
they could overlap while whole). Now contacts are stiff (`o_solref` 0.004 s, the stiffest the 2 ms step
allows), a cut leaves the two pieces apart and colliding, and a test checks that a cut top rests on the stub
instead of sliding through it. The deepest contact is now 2-7 mm (fingers squeezing the cut pieces with the
jaws shut). The scripted expert, 100 layouts each: `pick_target` 100, `pick_clutter` 99, `grasp_stem` 91,
`cut_stem` 91, `cut_one` 100 (before: 100, 100, 88, 92, 100). The policy results above were measured with
the old physics.

### Step 1: a target that keeps moving (`--disturb drift`)

The named object slides on a winding path at a fixed speed whenever the gripper is open (it turns away
from the edge of the area and from the other objects). The demonstrations of
`dp_vit_lang_reactive_pt4k_rs_recover_drift` (dataset `pick_target_4k_rs_recover_drift`): 1237 of the
4000 slide while the expert follows the object, each at its own speed drawn between 1 and 3 cm/s (`--drift_cm_s 2`: 0.5 to 1.5 times it); 789 are moved during the reach and 672 at the
grasp; 1302 are undisturbed.

| Who | 1 cm/s | 2 cm/s | 4 cm/s |
|---|---|---|---|
| expert, one plan per episode | 86/100 | 47/100 | 14/100 |
| expert, follows the object (shifts its plan by moves up to 4 cm, plans again beyond) | 98/100 | 99/100 | 97/100 |
| policy trained on clean demonstrations (`dp_vit_lang_reactive_pt4k_posfix`) | 94/100 | 62/100 | 10/100 |
| policy trained on random starts and recoveries (`..._pt4k_rs_recover_posfix`) | 94/100 | 78/100 | 27/100 |
| policy trained with sliding objects as well (`..._pt4k_rs_recover_drift`) | 96/100 | 88/100 | 70/100 |

The sliding demonstrations cost nothing elsewhere. The same policy on the battery of the table "How each
policy copes outside the conditions it was trained in": standard 89/100 / 93/100, second set of layouts
92/100, random start 89/100, moved at step 10 / 20 / 30 94/100, 89/97, 90/100, moved at the grasp
94/100 (99 retried), random start and moved at step 20 90/97, random start and moved at the grasp 87/99;
2 flow steps 99/100; cameras frozen on the first frame 0/100; expert drives 10 / 25 steps toward another
object 90/100 / 91/100. Averaged weights, checkpoints 1 to 11: 15, 69, 76, 83, 89, 95, 88, 93, 87, 96, 93.

### Step 2: look-alikes (`pick_lookalike`)

Three cubes of one shape drawn from red, orange, pink and dark red; only the colour word of the
instruction tells them apart. The expert takes the named cube in 100/100 (one plan, and planning again).

| Policy | Look-alikes | Closed at the named cube |
|---|---|---|
| clean demonstrations, never shown look-alikes | 22/100 | 34% |
| random starts and recoveries, never shown look-alikes | 24/100 | 33% |
| trained on look-alikes (`dp_vit_lang_reactive_lookalike4k_rs_recover`, seed 42) | 35/100 / 28/100 | 43% |
| the same, other seeds (`..._seed43`: `--data.seed 43 --hparams.seed 43`) | 89/100 / 93/100 | |
| the same, a third pair of seeds (`..._seed44`) | 88/100 / 91/100 | |
| the same as seed 42 for 10M samples (`..._10m`) | 80/100 / 89/100 | 85% |
| trained on the clutter scenes of step 3, which include the same cubes | 86/100 | 100% |
| trained on the clutter scenes without the leaves (`dp_vit_lang_reactive_mixed4k_rs_recover`; on its own task 96/100 / 93/100) | 97/100 | |

Look-alikes are learnable from look-alike scenes alone, but when the policy starts to tell them apart
depends on the seeds. Averaged weights per checkpoint (about 0.45M samples apart; wrong cube lifted in
brackets):

| Run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| seed 42 | 28 (59) | 34 (65) | 30 (67) | 38 (68) | 54 (58) | 25 (67) | 22 (67) | 36 (56) | 33 (57) | 37 (52) | 28 (59) |
| seed 43 | 24 (52) | 83 (1) | 92 (0) | 93 (0) | 83 (0) | 87 (0) | 89 (0) | 92 (0) | 83 (0) | 90 (0) | 93 (0) |
| seed 44 | 24 (60) | 36 (64) | 30 (65) | 56 (44) | 88 (3) | 83 (0) | 90 (1) | 91 (0) | 91 (0) | 91 (0) | 91 (0) |
| seed 42, 10M samples (checkpoints 0.9M apart) | 32 (62) | 31 (63) | 17 (37) | 48 (56) | 55 (48) | 59 (47) | 81 (23) | 84 (21) | 88 (17) | 80 (19) | 89 (15) |
| clutter, no leaves (its own task) | 9 (29) | 68 (1) | 84 (0) | 90 (0) | 88 (0) | 95 (0) | 95 (0) | 94 (0) | 91 (0) | 91 (0) | 93 (0) |
| clutter with leaves (its own task) | 6 (17) | 75 (0) | 81 (0) | 87 (0) | 85 (0) | 83 (0) | 84 (0) | 82 (0) | 82 (0) | 88 (0) | 86 (0) |

The switch is sudden, as on `pick_target` (notes: "Looking at the scene arrives late, and all at once"):
from a wrong cube in about 60% of episodes to none within one checkpoint. With seed 43 it comes after
about 0.9M samples, with seed 44 after about 2M, with seed 42 not within 5M. In the two runs whose scenes
also hold other shapes it came by the second checkpoint. Seed 42 with twice the samples does learn, but
gradually rather than all at once: 89/100 at the end, a wrong cube still lifted in 15%. A look-alike run that has not switched by the
end of its budget looks exactly like one that cannot learn the task; a second seed is what tells them
apart.

What carries over: the policy trained on clutter without leaves picks the named look-alike in 97/100
and, never having seen a leaf, 74/100 on clutter with leaves; the look-alike policy with seed 43 (93/100
on its own task) manages 42/100 on clutter, with a wrong object lifted in 34%.

### Step 3: clutter and occlusion (`pick_clutter`)

Four objects from seven (the four shapes of `pick_target` and the three look-alike cubes) and three
upright leaves, each standing between an object and the front camera; the leaves are seen, not touched.
The expert takes the named object in 100/100.

| Policy | Clutter | Closed at the named object |
|---|---|---|
| random starts and recoveries, never shown clutter | 35/100 | 51% |
| trained on look-alikes (step 2) | 17/100 | 30% |
| trained with sliding objects (step 1) | 46/100 | 54% |
| trained on clutter (`dp_vit_lang_reactive_clutter4k_rs_recover`) | 87/100 / 86/100 | 100% |

The clutter policy, averaged weights, checkpoints 1 to 11: 6, 75, 81, 87, 85, 83, 84, 82, 82, 88, 86.
Under the battery: moved at step 20 86/100, moved at the grasp 78/100, random start 78/100; sliding
(not in its demonstrations) at 1 cm/s 82/100, at 4 cm/s 42/100. On the plain three-shape task 87/100, on
the look-alikes 86/100.

### Step 4: a stem to grasp from the side (`grasp_stem`)

Three flowers drawn from four (red, orange, pink and purple heads on green stems in heavy bases); the instruction is "grasp
the stem of the ... flower". Success: the gripper is commanded shut with the named stem between the
fingers and inside the fingertips' depth, a finger touching it, the gripper's centre inside the band
7-11 cm above the table and the stem upright, for 10 control steps in a row. The expert (horizontal
gripper, coming in across the table from the side with more room) succeeds in 88/100; in 10 it stalls
before reaching the stem and never closes, in 2 it closes and fails.

| Policy | Grasp the stem |
|---|---|
| random starts and recoveries on `pick_target`, never shown stems | 0/100 |
| trained on stems (`dp_vit_lang_reactive_stem4k_rs_recover`) | 4/100 / 6/100 |

Over its checkpoints 1 to 11 the stem policy never passes 10/100 (averaged weights: 0, 1, 0, 3, 5, 5, 2, 4, 5, 3, 6).
Where it fails (checkpoint 9, averaged weights; 30 layouts rolled out with every control
step recorded): in 16 it never closes within 3 cm of the named stem; in 13 the stem is held by the test
above at some step, but the hold lasts 3-9 steps before a finger loses the stem; 1 succeeds. Over the
closed steps within 3 cm of the named stem, no finger touches it 56% of the time, the stem is outside the
fingertips' depth 32% of the time, outside the jaws sideways 20%, the gripper outside the band 20%. The
first close is nearest the named stem in 60% of episodes (chance 33%): the flowers' heads are themselves
look-alikes (red, orange, pink). The evaluation now also reports `caught_rate`, the share of episodes in
which the named object was held (stems) or lifted at any step: for the final stem policy, 52/100 caught
and 6/100 held for 10 steps. Executing 4 actions per chunk instead of 8 does not help (1/100, caught 40/100).

Other seeds do not change it: `..._stem4k_rs_recover_seed43` ends at 2/100 / 3/100 (never above 4).
Twice the samples help slowly (`..._stem4k_rs_recover_10m`, averaged weights per checkpoint: 0, 0, 4, 5, 7,
4, 10, 5, 13, 8, 12; final 14/100 / 12/100). It closes in almost every episode and catches the named stem
in about 40%, but in another 40-47% it holds another stem, and its first close is nearest the named stem
in only 41-46%: the step-2 problem (telling look-alikes apart) is back, and not solved by 10M samples
here. Where it goes wrong shows when the expert drives the first K control steps
toward the named stem and the policy takes over (final checkpoint, averaged weights):

| Expert drives | Grasp the stem (10 steps) | Caught at some step | First close nearest the named stem | Cut the named stem (3 steps) |
|---|---|---|---|---|
| nothing | 6/100 | 52/100 | 60% | 9/100 (19 other stems cut) |
| 20 steps (1 s; the expert's close comes at about step 60) | 7/100 | 83/100 | 88% | |
| 35 steps | 10/100 | 83/100 | 90% | 58/100 (1 other) |
| 50 steps | 10/100 | 84/100 | 92% | 66/100 (1 other) |

One second of the expert is enough to make the policy catch the named stem most of the time, so the
first failure is at the very start: committing to a stem and a side. The expert takes the side whose
path in passes farthest from the other stems, so in a given layout either side is about as likely, and
the two sides need opposite turns of the wrist from the first step. A second failure is holding still:
even started well it keeps the stem for 10 steps in only a tenth of the episodes, though for 3 steps (a
cut) in about 60%.

`collect.py --expert_side preferred` makes the side follow from where the stem stands: in from the outer
edge of the table toward its middle, the other side only when that path passes within 4 cm of another
stem. The expert cuts 90/100 that way (92/100 with the clearance rule). A first version, always the side
away from the front camera, cut only 73/100: it failed on stems right of the robot's middle line (20 of
36).

### Step 5: a cut (`cut_stem`)

The same scene; the instruction is "cut the stem of the ... flower". Each flower is built as a base and
a top part (upper stem and head) held by a weld; when the test of step 4 holds on a stem for 3 control
steps in a row, the stem is cut at the gripper's height (clipped to the band) and the top part falls.
Cutting the named stem is a success; cutting any other ends the episode as a failure.

| Who | Cut the named stem | Cut another stem |
|---|---|---|
| expert (one plan, and planning again) | 92/100 | 0/100 |
| the stem policy of step 4, never shown a cut | 9/100 | 19/100 |
| trained on cuts (`dp_vit_lang_reactive_cut4k_rs_recover`) | 0/100 / 0/100 | 0/100 / 3/100 |
| trained on cuts coming in from the outer edge (`..._cut4k_rs_recover_outer`) | 3/100 / 2/100 | 2/100 / 2/100 |

The policies trained on cuts do worse than the stem policy they were meant to improve on: 0-7/100 over
their checkpoints with either side rule. The outer-edge one closes its gripper in 80-91% of episodes, its
first close is nearest the named stem in 59-72% (the stem policy: 60%), yet the named stem is caught at
any step in only 5-6%. Rolled out step by step (30 layouts, final checkpoint, averaged weights): in 96
closed control steps within 3 cm of the named stem, the stem lies between the jaws and inside the band,
but no finger touches it in 98% of them. The gripper is commanded shut for about three steps and then
opened again, before the fingers (about 4 steps from open to the stem) arrive. The demonstrations
explain it: a cut ends the episode 3 steps after the jaws reach the stem, so the shut gripper appears in
only the last 6-7 frames of each one (the stem demonstrations hold it for 13-14), and in no frame does
the scene show a shut gripper still waiting for a stem.

`collect.py --tail_steps N` keeps recording N frames after each success with the robot holding its last
command, so every cut demonstration ends with the jaws shut for 16-17 frames. To separate cutting from
choosing the stem, `cut_one` is the same cut with a single flower (the expert cuts 100/100 with either
side rule). Final checkpoint, trained / averaged weights; all demonstrations come in from the outer edge:

| Policy | Task | Cut the named stem | Cut another stem | First close nearest the named stem |
|---|---|---|---|---|
| one flower (`dp_vit_lang_reactive_cutone4k_rs_recover_outer`) | `cut_one` | 0/100 / 1/100 | | |
| the same, other seeds (`..._seed43`) | `cut_one` | 0/100 / 0/100 | | |
| one flower, jaws held shut 10 frames past the cut (`..._cutone4k_rs_recover_outer_tail10`) | `cut_one` | **98/100 / 97/100** | | |
| three flowers, the same tail (`..._cut4k_rs_recover_outer_tail10`) | `cut_stem` | 23/100 / 22/100 | 51/100 / 50/100 | 26% / 30% |
| the same, other seeds (`..._cut4k_rs_recover_outer_tail10_seed43`) | `cut_stem` | 21/100 / 20/100 | 28/100 / 31/100 | 33% / 31% |

Averaged weights per checkpoint, cut (another stem cut in brackets):

| Run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| one flower, no tail | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 1 |
| one flower, tail | 36 | 80 | 87 | 92 | 92 | 99 | 97 | 100 | 99 | 95 | 97 |
| three flowers, tail | 14 (18) | 21 (30) | 22 (29) | 15 (45) | 27 (44) | 18 (47) | 23 (54) | 20 (47) | 24 (46) | 25 (49) | 22 (50) |
| three flowers, tail, seed 43 | 7 (14) | 13 (32) | 11 (33) | 24 (30) | 16 (34) | 16 (33) | 18 (38) | 25 (29) | 22 (33) | 20 (24) | 20 (31) |

Ten frames of a held gripper are the whole difference between a policy that never cuts and one that cuts
97 times in 100, from its first checkpoint on (36 after about 0.45M samples). With three flowers the
cutting itself is solved too: once the named stem is between the jaws it is cut almost every time (caught
24, cut 22). What is left is choosing the stem: the first close is nearest the named stem in 26-33% of
episodes, which is chance with three flowers, and another stem is cut in 31-50%. The instruction's colour
word is not used at all, the step-2 problem in a scene where it did not solve itself (red, orange and pink
heads are look-alikes; purple is the only colour far from the others).

Videos, recorded with the new physics (see "Physics change" above), final checkpoint, averaged weights:
the one-flower policy, 15 episodes recorded, 14 cut, 5 shown (`flower-step5a-cut-one-stem.mp4`; with
the new physics it cuts 93/100); the three-flower 10M-budget policy, 43 episodes recorded, 33 cut, 5
shown (`flower-step5-cut-the-named-stem.mp4`; 79/100 with the new physics, another stem cut in 8). After
each cut a script opens the jaws and draws the arm back so that the top can be seen to fall.

**Choosing the stem: twice the training budget.** The same 4000 demonstrations with the tail, trained for 10M
samples (`dp_vit_lang_reactive_cut4k_rs_recover_outer_tail10_10m`; checkpoints about 0.9M samples apart),
cut the named stem in 89/100 / 87/100, another stem in 3/100 / 6/100, and its first close is nearest the
named stem in 90% (the scripted expert cuts 92/100). Averaged weights per checkpoint (another stem cut in
brackets): 21 (32), 19 (50), 26 (43), 65 (23), 76 (9), 80 (3), 79 (3), 84 (4), 84 (8), 82 (8), 87 (6). Up to
about 2.7M samples it is the 5M run again; by about 3.6M it has started to use the colour word, all at once,
the same late and sudden switch as the look-alike cubes of step 2. That is before the 5M run ended,
so the difference is not simply more samples: the learning rate follows a cosine over the planned budget
(`lr_scheduler: cosine`, peak 5e-4), and at 3.6M samples this run still had about 71% of its peak rate, the
5M run about 18%. One seed of each so far. By flower: red 23/24, pink 23/25,
orange 22/28, purple 19/23 (averaged weights). Other seeds of the same run
(averaged weights per checkpoint, another stem cut in brackets):

| Run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| seed 42 | 21 (32) | 19 (50) | 26 (43) | 65 (23) | 76 (9) | 80 (3) | 79 (3) | 84 (4) | 84 (8) | 82 (8) | 87 (6) |
| seed 43 (`..._10m_seed43`) | 15 (25) | 19 (38) | 19 (38) | 21 (49) | 24 (45) | 31 (37) | 37 (41) | 35 (43) | 47 (38) | 34 (46) | 36 (35) |
| seed 44 (`..._10m_seed44`) | 13 (36) | 26 (38) | 17 (38) | 68 (10) | 84 (3) | 87 (3) | 92 (2) | 87 (0) | 92 (1) | 91 (1) | 88 (1) |
| 16000 demonstrations (`..._cut16k_rs_recover_outer_tail10_10m`) | 16 (30) | 23 (44) | 19 (48) | 22 (61) | 20 (57) | 21 (64) | 34 (57) | 29 (52) | 26 (56) | 32 (53) | 31 (56) |

Two seeds of three switch at the same checkpoint (about 3.6M samples) and end at 87-88/100 with another
stem cut in 1-6%; the third climbs slowly and ends at 36. From 16000 demonstrations the switch never comes
within 10M samples: four times the demonstrations at the same number of samples means each one is seen a
quarter as often. As with the look-alike cubes, a run that has not switched looks the same as one that
cannot; other seeds tell them apart.

### Step 6: one side shoot (`prune_one`), new physics

The pruning scene of the roadmap: a potted plant (main stem with a flower on top) on a motorised stand that
turns while one of its two push buttons is held down. In `prune_one` the plant has one side shoot, already
facing the robot; holding it with shut jaws 2-5 cm out from the main stem for 3 control steps cuts it off.
Touching the flower, pushing the main stem with more than 5 N, or cutting the main stem is damage and fails
the episode. The scripted expert succeeds in 100/100 with no damage. The demonstrations: 4000, random start
poses, the jaws held shut 10 frames past the cut (`--random_start --tail_steps 10`); 5M samples.

| Run | Pruned (trained / averaged) | Flower damaged | Damage: flower touched / main stem pushed (averaged) |
|---|---|---|---|
| seed 42 (`dp_vit_lang_reactive_prune_one4k_rs_tail10`) | 80/100 / 77/100 | 12 / 9 | 6 / 3 |
| seed 43 (`..._seed43`) | 89/100 / 84/100 | 6 / 6 | 6 / 0 |

Averaged weights per checkpoint (damage in brackets): seed 42: 14 (76), 19 (76), 37 (62), 45 (54), 61 (30),
69 (24), 78 (14), 78 (11), 74 (16), 81 (12), 77 (9); seed 43: 38 (36), 44 (29), 48 (31), 58 (20), 69 (14), 82 (4),
88 (7), 88 (7), 90 (5), 92 (5), 84 (6). Early on the policy damages the flower in most episodes (up to 76%);
damage falls as success rises, and what is left is mostly a touch of the flower head. A successful episode
takes about 120 control steps (6 s).

### Step 7: turning the plant (`prune_turn`), new physics

One side shoot at a random angle; when it points more than 25° away from the robot the plant has to be turned
first, by holding down the button that turns it the right way. The expert succeeds in 100/100 (211 control
steps on average). 4000 demonstrations as in step 6, 10M samples.

| Run | Pruned (trained / averaged) | Flower damaged (averaged) | Steps (success) | Degrees turned / needed | First press the short way |
|---|---|---|---|---|---|
| expert | 100/100 | 0 | 211 | 89 / 91 | 100% |
| seed 42 (`dp_vit_lang_reactive_prune_turn4k_rs_tail10_10m`) | 85/100 / 90/100 | 3 (flower touched) | 232 | 106 / 88 | 88% |
| seed 43 (`..._seed43`) | 81/100 / 83/100 | 10 (flower touched) | 226 | 95 / 85 | 87% |

Averaged weights per checkpoint (damage in brackets): seed 42: 31 (19), 46 (21), 74 (10), 83 (5), 80 (8), 85 (8),
89 (3), 82 (5), 87 (4), 90 (4), 90 (3); seed 43: 30 (16), 42 (24), 50 (21), 70 (9), 81 (9), 81 (12), 84 (5), 86 (4),
77 (9), 75 (9), 83 (10). The turning is purposeful, not random. At checkpoint 4 of seed 42 (83/100), rolled out on
60 other layouts with every button press recorded: when the shoot was out of reach it pressed a button in 43 of
46, never switched buttons, and at the cut the shoot pointed a median of 3° (at most 13°) from the robot; when the
shoot already faced the robot (within about 10°) it did not press. The first press went the short way in 34 of
43 (79%); the misses were mostly shoots that had to turn counter-clockwise (14 of 20 the short way, against 20 of
23 for clockwise), so the policy leaned toward one button. Going the long way still worked: it held the button
until the shoot came round. By the final checkpoint the short way is taken in 87-88%, and the policies take
about 10% longer than the expert and turn 10-20% further.

### Step 8: the full task (`prune`)

Two or three shoots at random angles: turn, cut, turn, cut. The expert succeeds in 100/100 in about 515 control
steps; an episode may last 1000. 2000 demonstrations, 10M samples, averaged weights per checkpoint (damage in
brackets): seed 42 (`dp_vit_lang_reactive_prune2k_rs_tail10_10m`): 0 (8), 0 (38), 0 (13), 2 (35), 9 (17), 22 (7),
35 (4), 37 (3), 41 (4), 39 (3), 34 (5); seed 43: 0 (24), 1 (19), 1 (20), 6 (4), 10 (8), 17 (3), 20 (9), 25 (8), 11 (7),
16 (12), 22 (10). Executing 4 or 16 actions per predicted chunk instead of 8 (seed 42, checkpoint 8, 37/100): 16
gives 39/100, 4 gives 18/100 with the flower damaged in 16. At checkpoint 5 the failures are mostly timeouts (74 and 82
of 100), not damage (17, 8). Rolled out on 20 layouts with every cut and press recorded, the policy cut at least
one shoot in 13 and two or more in 7; the first cut came 200-700 steps in and the next 300-450 steps later (the
expert needs about 515 for everything), and in the last 200 steps of the episodes that ran out of time the
gripper was mostly near neither an uncut shoot nor a button, and some turned the plant 450-560° in all. The same
checkpoint with twice the time (2000 steps) prunes 27 and 30 plants instead of 9 and 10, but 36 and 52 still run
out of time and the flower is damaged in more (37 and 18): it is slow and it wanders, and more time also means
more chances to touch the flower. The run planned for 20M samples (same demonstrations and seed,
`dp_vit_lang_reactive_prune2k_rs_tail10_20m`; checkpoints about 1.8M samples apart) prunes 29/100 at its
second checkpoint (about 3.6M samples), where the 10M runs were at 2-6: as in step 5, a learning rate that
decays over a longer budget learns faster per sample. Averaged weights per checkpoint (damage in
brackets): 0 (60), 29 (10), 67 (4), 65 (9), 69 (8), 76 (5), 79 (1), 73 (4), 79 (5), 80 (4), 79 (4); final
81/100 / 79/100 (trained / averaged), the flower touched in 3 and 4, the rest out of time; successful
episodes take about 640 control steps. The same budget from 4000 demonstrations (`..._prune4k_rs_tail10_20m_seed43`)
prunes 84/100 at checkpoint 6 (12 out of time, the flower damaged in 4; successful episodes take about 660
control steps); the video `flower-step8-prune.mp4` shows that checkpoint (11 episodes recorded, 7 pruned, 4
shown; quiet stretches at 2x; after the last cut a script opens the jaws and draws the arm back). At checkpoint 3 (67/100) the other 29
ran out of time and 4 touched the flower; successful episodes took 723 control steps on average (the expert
about 515).

All five 20M runs, 100 layouts per checkpoint, final checkpoint as trained / averaged weights, the best
averaged checkpoint, and the flower damaged at the final averaged checkpoint:

| Demonstrations | Seed | Final (trained / averaged) | Best averaged (checkpoint) | Flower damaged (final) |
|---|---|---|---|---|
| 2000 | 42 | 81/100 / 79/100 | 80/100 (10) | 4 |
| 2000 | 43 | 44/100 / 56/100 | 59/100 (10) | 2 |
| 2000 | 44 | 80/100 / 78/100 | 82/100 (9) | 7 |
| 4000 | 42 | 78/100 / 65/100 | 78/100 (7) | 2 |
| 4000 | 43 | 76/100 / 76/100 | 84/100 (6, 8) | 6 |

Averaged weights per checkpoint: 2000 demonstrations, seed 43: 0, 2, 1, 22, 36, 50, 46, 52, 54, 59, 56; seed 44:
0, 32, 63, 67, 76, 76, 74, 79, 82, 73, 78; 4000 demonstrations, seed 42: 0, 1, 25, 55, 63, 77, 78, 65, 69, 65, 65;
seed 43: 0, 20, 53, 55, 75, 84, 82, 84, 79, 80, 76. Twice the demonstrations do not help at this budget: the
final checkpoints of the 4000-demonstration runs (65-78) sit inside the range of the 2000-demonstration runs
(56-81). The seed matters more: seed 43 of the 2000-demonstration runs learns late (1 at checkpoint 3, where the
other two seeds are at 63-67) and never catches up. Between neighbouring checkpoints a run moves by up to 13, so a best
checkpoint picked from eleven is an optimistic number; the final checkpoints are the fair comparison. Once in
five runs the averaged weights end well below the trained ones (65 against 78). The failures are mostly running
out of time, as at 10M; the flower is damaged in 2-7.

Twice the budget again, 40M samples (2000 demonstrations, seed 42, `dp_vit_lang_reactive_prune2k_rs_tail10_40m`;
checkpoints about 3.6M samples apart), averaged weights per checkpoint (damage in brackets): 0 (57), 28 (16), 46
(11), 51 (7), 64 (6), 78 (6), 69 (8), 77 (5), 76 (11), 76 (8), 80 (2); final 75/100 / 80/100 (trained / averaged),
successful episodes take about 650 control steps. The same as at 20M (81/100 / 79/100, about 640 steps): past
20M samples a longer budget does not help, and the policy is no faster.

**Takeover demonstrations (DAgger-style), first attempt: worse.** Most failures are the policy wandering into
states the demonstrations never show, so a second dataset starts from such states: the final averaged
checkpoint of `..._prune2k_rs_tail10_20m` drives the first K control steps (K uniform in 0-700), then the
scripted expert takes over from wherever the arm is (`collect.py --policy_ports`; the expert first backs the
hand out of the plant and returns to the lane in front of it) and only its part is recorded, only when it
succeeds. Of 2581 attempts, 369 ended before the handover (the policy pruned the plant in 313 and damaged
it in 56); of the 2212 handovers the expert succeeded in 2033 (92%) and touched the flower in 160; the
2000 kept episodes were handed over at a median K of 296, with 0, 1 and 2 shoots already cut in 868, 841 and
291. Trained for 20M samples on these plus the 2000 ordinary demonstrations (`..._prune2k_takeover2k_20m`),
averaged weights per checkpoint (damage in brackets): seed 42: 0 (31), 0 (47), 1 (9), 0 (11), 0
(9), 0 (15), 0 (24), 0 (27), 1 (28), 0 (26), 0 (25); seed 43: 0, 32, 45, 49, 54, 48, 38, 30, 16, 22, 23 (final
damage 22); seed 44: 13, 40, 60, 73, 67, 53, 41, 32, 25, 25, 28 (final damage 22). Final 0/100 / 0/100, 27/100
/ 23/100 and 19/100 / 28/100 (trained / averaged), against 79, 56 and 78 without them: the runs rise, then
fall as training goes on, timing out more and touching the flower more (seed 44 at checkpoint 9: 25 pruned, 48
out of time, 26 flower touched). Two faults in the dataset: it had no tail (`--tail_steps 0`; the ordinary half
has 10), and the expert's back-out and lane return after a takeover are moves the ordinary expert never
makes (4% of the takeover frames, in 92% of its episodes), so near a shoot the two halves teach opposite
actions. Both are fixed in a second takeover dataset.

**Takeover demonstrations, corrected: no better on average.** The second dataset (`prune_2k_takeover2kv2`, same
policy and handover range, other layouts) has the tail of 10 steps and leaves out the frames of the back-out and
lane return: the recording starts once the expert is on its ordinary plan (1827 of the 2000 kept episodes began
with such moves; 32,062 steps were left out, a median of 14 per episode). Of 2615 attempts, 389 ended before the
handover (335 pruned, 54 flower touched) and the expert failed after 188 handovers (163 flower touched, 8 main
stem pushed, 17 out of time); the kept episodes were handed over at a median K of 300. Trained for 20M samples on
these plus the same 2000 ordinary demonstrations, averaged weights per checkpoint (damage in brackets):

| Seed | Averaged weights per checkpoint | Final (trained / averaged) | Damaged (final) | Without takeover demonstrations |
|---|---|---|---|---|
| 42 (`..._prune2k_takeover2kv2_20m`) | 0, 27, 69, 72, 81, 84, 77, 82, 85, 78, 83 | 79/100 / 83/100 | 7 | 81/100 / 79/100 |
| 43 (`..._seed43`) | 0, 1, 0, 1, 12, 16, 25, 24, 24, 19, 24 | 25/100 / 24/100 | 7 | 44/100 / 56/100 |
| 44 (`..._seed44`) | 0, 48, 69, 65, 59, 65, 75, 70, 60, 69, 68 | 73/100 / 68/100 | 16 | 80/100 / 78/100 |

No collapse this time, so the faults of the first dataset caused it (which of the two was not tested apart). But
the takeover demonstrations do not help either: one seed gains a little (85/100 at checkpoint 9 is the best of
any pruning checkpoint, 83/100 at the end), the other two lose more, and the seed that learns late learns later
still. Step 8 stands at about 80/100 on two seeds of three, with most failures out of time.

**Memory: a frame from one second ago.** The policies so far see one frame per camera, and rolled out they wander
between shoots. Three ways of giving the policy a memory, each trained like `..._prune2k_rs_tail10_20m` (2000
demonstrations, 20M samples), final checkpoint, trained / averaged weights, successful episodes' mean length:

| Memory | Run | Final (trained / averaged) | Flower damaged | Steps per success | Without memory, same seed |
|---|---|---|---|---|---|
| Frames t-1 and t, states t-1 and t, the previous action (`dp_vit_lang`) | `dp_vit_lang_prune2k_rs_tail10_20m` | 0 at checkpoints 1-3, stopped | 40, 6, 2 | - | 81/100 / 79/100 |
| Frames t-1 and t, no previous action (`dp_vit_lang_frames`) | `dp_vit_lang_frames_prune2k_rs_tail10_20m` | 53/100 / 35/100 | 1 | about 810 | 81/100 / 79/100 |
| Frames t-20 and t (1 s back), no previous action (`dp_vit_lang_frames_1s`), seed 42 | `dp_vit_lang_frames_1s_prune2k_rs_tail10_20m` | 77/100 / 70/100 | 2 | about 700 | 81/100 / 79/100 |
| The same, seed 43 | `..._seed43` | 86/100 / 89/100 | 4 | about 680 | 44/100 / 56/100 |
| The same, seed 44 | `..._seed44` | 93/100 / 90/100 | 1 | about 670 | 80/100 / 78/100 |

Averaged weights per checkpoint, 1 s memory: seed 42: 8, 32, 36, 56, 63, 65, 73, 73, 69, 76, 70; seed 43: 13, 50, 78,
77, 77, 84, 87, 79, 90, 80, 89; seed 44: 1, 37, 49, 74, 85, 87, 91, 91, 91, 93, 90. The previous action breaks the policy again (it repeats its last action, as with
`pick_target`), and the previous frame alone does worse than no memory. A frame from a second ago does not hurt the
seed that learned well without memory (70-77 against 79-81), lifts the seed that learned late from 56 to 89, and
lifts seed 44 from 78 to 90 (93 trained, 1 flower touched): over three seeds 70/89/90 against 79/56/78 without memory,
the best final scores of any pruning runs so far. It does not make the policy
faster (about 680-700 steps per success, as without memory, against the expert's 515): it fails less often, not
quicker. Over three seeds the memory helps on average (83 against 71) and on two of the three.

**Test situations and robustness.** `tutorial/test-situations.md` adds situations on top of any plant task
(`--scenario`): changed lighting, a knocked camera, another bench, distractor objects, wind, a bumped plate, a sticky
button. A "/test" half of each visual one is never used for training (grow lights, a camera moved 3-4 cm, the
greenhouse, other distractors). A bug found on the way: every leaf was drawn about 29 mm from its collision box and
turned on its side (`leaf_fix`, off by default so earlier results stay comparable). Final averaged weights, 100
layouts per situation (successes):

| Policy | plain | lighting (/test) | camera (/test) | bench (/test) | distractors (/test) | wind | bump | sticky |
|---|---|---|---|---|---|---|---|---|
| Step-8 baseline, old leaves (`dp_vit_lang_reactive_prune2k_rs_tail10_20m`) | 79 (74 with the leaves fixed) | 17 (0) | 4 (0) | 13 (0) | 71 (69) | 75 | 74 | 49 |
| Same recipe, demonstrations with the leaves fixed (`..._prune2k_leaffix_20m`) | 76 | 13 (0) | 3 (0) | 19 (0) | 56 (74) | 74 | 73 | 52 |
| Same, with a third of the demonstrations under varied lighting, camera, bench and distractors (`..._prune2k_leaffix_vis_20m`) | 5 | 2 (0) | 2 (1) | 6 (2) | 7 (11) | 4 | 7 | 4 |

The policies cope with physical disturbances (wind, a bump, distractors cost 1-20) and fail when what the camera
sees changes (lighting, camera, bench: 0-19). With the leaves drawn where they are, the policy learns sooner (60/100
at checkpoint 2 against 2-32 for the earlier runs) but ends at the same level (76). Mixing visual variation into a
third of the demonstrations at this budget stops the policy from learning the task at all (0-10 over all eleven
checkpoints), so it is not a way to robustness here; gentler variation or a longer budget would be the next try. The
sticky button costs about 25 points: the policies do not notice a press that did nothing.

**Paired re-rendering: no better.** `sim/pickup/rerender.py` replays the 2000 leaf-fixed demonstrations bit for bit
and draws each again in other looks (lighting, camera, bench), with states and actions unchanged, so a look can only
teach what does not matter: 6000 episodes, a third in the plain look. With the 1 s memory policy, 20M samples:

| Policy | plain | lighting (/test) | camera (/test) | bench (/test) | distractors (/test) | wind | bump | sticky |
|---|---|---|---|---|---|---|---|---|
| Plain demonstrations, seed 42 (`dp_vit_lang_frames_1s_prune2k_leaffix_20m`) | 87 | 3 (0) | 2 (2) | 2 (0) | 72 (85) | 82 | 79 | 38 |
| Plain demonstrations, seed 43 (`..._seed43`) | 80 | 2 (0) | 4 (2) | 0 (0) | 60 (79) | 78 | 76 | 38 |
| Paired, seeds 42 and 43 (`..._leaffix_paired_20m`, `..._seed43`), stopped at checkpoint 9 of 11 | 2, 16 | - | - | - | - | - | - | - |

The plain policies with memory are as brittle as the ones without (lighting, camera, bench: 0-4). The paired runs
learn the plain look per frame as well as the plain runs do, and the new looks far better (with the expert driving,
the predicted joints are off by 0.029 under changed lighting against 0.112 for the plain policy, and 0.025 against
0.025 in the plain look), but driving themselves they fail (87-90% of episodes never make the first cut; they shuttle
between the buttons and the stem and push the main stem in 16-23%). A check of the data found frames, actions,
cameras, image format and statistics all identical to the source. One bug was found on the way: the distractors look
was never drawn (a parked distractor resting on the floor counted as touching the trajectory), so those copies fell
through to lighting; fixed, not re-run. Like the visual-variation run above, variation that the frames learn well
still breaks the closed loop, so robustness needs another route than more looks in the demonstrations.

**A pretrained image encoder keeps half its success when the look changes.** The named-shoot policies of step 9
include two with a pretrained vision-language backbone (`vla_qwen_tokens_reactive_named4k_2500k`, seeds 42 and 43:
Qwen3-VL-2B, trained 2.5M samples). Their report card against the from-scratch ViT policy (`dp_vit_lang_reactive`), final
averaged weights, 100 layouts per cell, successes on `prune_named`:

| Policy | Samples | plain | lighting (/test) | camera (/test) | bench (/test) | Visual mean, share of plain kept |
|---|---|---|---|---|---|---|
| Qwen3-VL backbone, seed 42 | 2.5M | 21 | 14 (9) | 7 (11) | 10 (14) | 10.8, 52% |
| Qwen3-VL backbone, seed 43 | 2.5M | 22 | 13 (5) | 10 (8) | 14 (16) | 11.0, 50% |
| From-scratch ViT, seed 42 | 2.5M | 22 | 5 (0) | 4 (6) | 6 (1) | 3.7, 17% |
| From-scratch ViT, seed 42 (`dp_vit_lang_reactive_named4k_20m`) | 20M | 53 | 11 (1) | 9 (5) | 25 (19) | 11.7, 22% |
| From-scratch ViT, seed 43 | 20M | 62 | 9 (2) | 9 (5) | 22 (20) | 11.2, 18% |
| From-scratch ViT, seed 44 | 20M | 67 | 7 (1) | 9 (8) | 8 (8) | 6.8, 10% |

At the same plain score (21-22) the pretrained backbone solves 65-66 of the 600 visual episodes against 22 for the
from-scratch ViT, and under grow lights never seen in training (lighting/test) 9 and 5 against 0-2 for every
from-scratch run. The pretrained policies were only trained to 2.5M samples, so they do not yet do the task well: in
absolute visual successes they match the 20M from-scratch runs. Under test now, with the same demonstrations and
recipe as `dp_vit_lang_frames_1s_prune2k_leaffix_20m` (20M samples, seed 42): the small policy on a frozen pretrained
image encoder in place of its own ViT (the Qwen3-VL vision tower's 196 patch features per image, on plain and on
paired demonstrations; DINOv2-B with registers at 224 and at 448 pixels), and the from-scratch policy with image
augmentation (shift, brightness, contrast, white balance, colour overlays that keep the colour cues).

**A frozen DINOv2 encoder: first real robustness to lighting (interim, checkpoint 6 of 11).** The 1 s memory policy with
the frozen DINOv2-B (registers) patch tokens at 224 pixels in place of its own ViT (`dp_dinov2_lang_frames_1s_prune2k_leaffix_20m`,
seed 42), averaged weights at checkpoint 6, 100 layouts per cell:

| Policy | plain | lighting (/test) | camera (/test) | bench (/test) |
|---|---|---|---|---|
| From-scratch ViT, 1 s memory (`dp_vit_lang_frames_1s_prune2k_leaffix_20m`, final) | 87 | 3 (0) | 2 (2) | 2 (0) |
| Frozen DINOv2 at 224 px (checkpoint 6) | **92** | **48 (43)** | **20 (7)** | 1 (0) |

It learns faster than any from-scratch run (59, 77, 88, 88, 91, 92 over checkpoints 1-6, against 9, 50, 64, 82, 82, 87),
keeps about half its success under the training lights (flicker 22, grow lights 18, noon 6, dusk 2 of the 48) and 43 under
grow lights never seen in training, where every from-scratch policy scored 0-2. A moved camera costs most of it (20, and
7 for the larger held-out moves; the failures run out of time), and another bench all of it: the 199 lost episodes all
run out of time with nothing damaged, as if the policy does not engage at all. Interim results of the other runs: the
frozen Qwen3-VL tower learns on paired demonstrations (36 and 54 at checkpoints 1-2), where the from-scratch ViT never
did; augmentation as set stops the from-scratch policy from learning the task (7/100 at the end); DART-style noisy
demonstrations learn slowly (25 at checkpoint 5); the paired consistency loss had not started to learn at checkpoint 3.

**Final report cards: two seeds of the frozen DINOv2 policy, and two failures.** Final averaged weights (checkpoint
11), 100 layouts per cell:

| Policy | plain | lighting (/test) | camera (/test) | bench (/test) | distractors (/test) | wind | bump | sticky |
|---|---|---|---|---|---|---|---|---|
| From-scratch ViT, 1 s memory, seed 42 (reference) | 87 | 3 (0) | 2 (2) | 2 (0) | 72 (85) | 82 | 79 | 38 |
| Frozen DINOv2 at 224 px, seed 42 (`dp_dinov2_lang_frames_1s_prune2k_leaffix_20m`) | 92 | 53 (55) | 15 (5) | 0 (0) | 74 (82) | 89 | 89 | 50 |
| Frozen DINOv2 at 224 px, seed 43 (`..._seed43`) | 95 | 46 (47) | 10 (4) | 1 (0) | 85 (88) | 89 | 91 | 58 |
| Frozen DINOv3-B/16 at 224 px, seed 42 (`dp_dinov3_lang_frames_1s_prune2k_leaffix_20m`) | 91 | 43 (70) | 12 (6) | 0 (0) | 66 (69) | 91 | 89 | 49 |
| Frozen DINOv3-B/16 at 448 px, 2 x 2 pooled, seed 42 (`dp_dinov3_448_lang_frames_1s_prune2k_leaffix_20m`) | 83 | 44 (64) | 7 (3) | 0 (0) | 68 (67) | 81 | 83 | 48 |
| DART-style noisy demonstrations, from-scratch ViT (`dp_vit_lang_frames_1s_prune2k_leaffix_dart01_20m`) | 40 | 2 (0) | 3 (2) | 0 (0) | 16 (32) | 39 | 43 | 22 |
| Paired consistency loss, from-scratch ViT (`dp_vit_lang_frames_1s_twin_prune2k_leaffix_paired_20m`) | 0 | 0 (0) | 0 (1) | 0 (0) | 0 (0) | 2 | 1 | 0 |

The frozen DINOv2 encoder holds across two seeds: the best plain pruning of any policy (92 and 95), about half of it
kept under changed light (46-55, and 47-55 under lights never seen in training), and the physical situations better
than from scratch too (wind 89, bump 89-91, a sticky button 50-58 against 38). A moved camera (4-15) and another bench
(0-1) still defeat it: on the bench it does not engage at all. Noise injected into the expert's joints (0.01 rad) halves
plain success and buys no robustness. Twice the resolution (DINOv3 at 448 pixels, trained at 119 samples/s against 414) is no more robust than at 224 and a little worse in the training scene (83 against 91): the gain comes from the pretrained encoder, not from more pixels; the consistency loss between a frame and its re-rendered twin keeps the
from-scratch policy from learning at all, as the paired data alone did.

**A frozen encoder on paired demonstrations: the first policy that holds when the camera or the bench changes (interim).**
The frozen Qwen3-VL vision tower trained on the paired demonstrations (the plain ones plus the same ones drawn again
under other lighting, camera poses and benches; `dp_tower_lang_frames_1s_prune2k_leaffix_paired_20m`, seed 42), final
averaged weights, set against the same tower on plain demonstrations (`dp_tower_lang_frames_1s_prune2k_leaffix_20m`,
complete card), 100 layouts per cell:

| Policy | plain | lighting (/test) | camera (/test) | bench (/test) | distractors (/test) | wind | bump | sticky |
|---|---|---|---|---|---|---|---|---|
| Frozen Qwen3-VL tower, plain demonstrations | 92 | 29 (1) | 10 (8) | 18 (14) | 73 (87) | 85 | 86 | 58 |
| Frozen Qwen3-VL tower, paired demonstrations | 80 | 60 (29) | 51 (53) | 37 (16) | 61 (59) | 84 | 78 | 56 |

On plain demonstrations the tower is as good a pruner as DINOv2 (92) but holds less of it under new lighting (29, and
1 under lights never seen, against DINOv2's 53 and 55). Trained on the paired demonstrations it gives up 12 in its own
room and gains everywhere the look changes: lighting 29 to 60, camera 10 to 51 (8 to 53 for the larger held-out moves),
bench 18 to 37. Distractors fall (73 and 87 to 61 and 59): the one look the paired demonstrations lack, since the
distractors look was never drawn in them (the placement bug fixed above). Every policy trained on plain demonstrations scored 0-15 under a moved camera and 0-18 on another
bench, and the from-scratch ViT never learned from the paired data at all: a frozen pretrained encoder is what lets the
paired looks be learned, and the looks are what carry over to the camera and the bench. Runs of the same with frozen
DINOv2 (seeds 42, 43, 44) and DINOv3 are under way.

**Frozen DINOv2 on paired demonstrations: robust everywhere the look changes, over two seeds.** The policy with the frozen
DINOv2-B (registers) patch tokens at 224 pixels, trained on the paired demonstrations
(`dp_dinov2_lang_frames_1s_prune2k_leaffix_paired_20m`, seeds 42 and 43), final averaged weights, 100 layouts per cell:

| Policy | plain | lighting (/test) | camera (/test) | bench (/test) | distractors (/test) | wind | bump | sticky |
|---|---|---|---|---|---|---|---|---|
| Frozen DINOv2, paired demonstrations, seed 42 | 88 | 80 (74) | 71 (58) | 44 (30) | 85 (78) | 84 | 78 | 51 |
| Frozen DINOv2, paired demonstrations, seed 43 | 81 | 81 (72) | 62 (44) | 46 (33) | 65 (71) | 74 | 71 | 43 |
| Frozen DINOv2, paired demonstrations, seed 44 | 63 | 74 (65) | 58 (42) | 36 (17) | 62 (64) | 73 | 57 | 39 |
| Frozen DINOv3-B/16, paired demonstrations, seed 42 (`dp_dinov3_lang_frames_1s_prune2k_leaffix_paired_20m`) | 91 | 78 (72) | 67 (58) | 52 (28) | 86 (85) | 91 | 83 | 50 |

Against the same encoder on plain demonstrations (92 and 95 plain; lighting 53 and 46, camera 15 and 10, bench 0 and 1)
the paired demonstrations cost 7-14 in the training scene and lift every visual change: lighting to 80-81 (72-74 under
lights never seen), a moved camera to 62-71 (44-58 for the larger held-out moves), another bench to 44-46 (30-33 for
benches never seen). It holds more than the Qwen3-VL tower on the same data (lighting 60, camera 51, bench 37). This is
the first policy that keeps most of its success under every visual change tested, against 0-4 for the from-scratch
policy.

A third DINOv2 seed is weaker everywhere (63 in the training scene), so the spread between seeds is wide; frozen DINOv3
on the same paired demonstrations keeps the training scene (91) and holds as well under the changes (lighting 78,
camera 67, bench 52). On plain demonstrations neither twice the resolution (DINOv2 at 448 pixels, 2 x 2 pooled: 92 plain,
lighting 52 (74), camera 9 (7), bench 0 (0)) nor mild augmentation (shift up to 4 pixels, brightness, contrast and
white balance at half strength, no overlays: 84 plain, lighting 54 (76), camera 26 (13), bench 2 (1)) reaches the camera
or the bench: the looks have to be in the demonstrations.

**Aim drills.** Seven motor drills on the bare table (`tutorial/aim-range.md`: touch, touch along a pin, stop on,
follow, flick between, press, pinch; the expert solves each at 499-500/500), as practice for the arm. Co-trained with
pruning (75% pruning, 25% drills, `dp_vit_lang_reactive_prune2k_aim8k_co27m`): 22/100 on pruning (66 on the drills),
against 79 without drills. Pretrained on drills, then fine-tuned 20M on pruning
(`dp_vit_lang_reactive_prune2k_from_aim8k_20m`): 74/100, ahead early (23 at its first pruning checkpoint, where the
earlier runs were at 0) and level at the end. Under the situations: wind 69, bump 64, sticky 32, lighting 17, camera
3, against 75, 74, 49, 17, 4 without drills. The drills do not help pruning; avoidance drills (reaching into boxes,
through gaps, around a hot zone) are built and collected but not trained.

### Step 9: named shoots (`prune_named`)

The plant of `prune` (2-3 shoots at any angles); the instruction names one shoot by its height on the stem (lowest,
middle when there are three, highest), and the robot turns the plant if needed and cuts that shoot only. The episode
ends at that cut (450 steps at most); cutting another shoot ends it as a wrong shoot. Height was chosen because it does
not change as the plate turns and reads clearly in the front camera; shoot lengths differ by too little, and a coloured
tag is a few pixels at 224 px. 24 training phrasings (one word per position, two nouns, four sentence frames).
`prune_named_heldout` uses the same layouts and named shoots with phrasings never trained on, a third each: new words
for the position ("bottom", "uppermost", "nearest the pot", "between the other two"), new sentence frames ("snip ...",
"please trim away ... but spare the others"), or both with new nouns ("branch", "offshoot"). The scripted expert succeeds
in 99/100. 4000 demonstrations with random starts and a tail of 10 (`prune_named_4k_rs_tail10`).

Final checkpoint, averaged weights, 100 layouts each (successes; wrong shoot / damaged / out of time):

| Policy | Budget | Training phrasings | Held-out phrasings | Held out by kind (new words / new frame / both) |
|---|---|---|---|---|
| `dp_vit_lang_reactive` (49M), seed 42 | 20M | 53 (9 / 20 / 18) | 28 (12 / 30 / 30) | 11 / 14 / 3 |
| the same, seed 43 | 20M | 62 (7 / 5 / 26) | 36 (28 / 6 / 30) | 7 / 21 / 8 |
| the same, seed 44 | 20M | 67 (2 / 14 / 17) | 41 (22 / 14 / 23) | 9 / 24 / 8 |
| the same, seed 42 | 2.5M | 22 (3 / 41 / 34) | 20 (13 / 38 / 29) | 3 / 12 / 5 |
| `vla_qwen_tokens_reactive` (Qwen3-VL-2B), seed 42 | 2.5M | 21 (10 / 26 / 43) | 18 (16 / 24 / 42) | 4 / 12 / 2 |
| the same, seed 43 | 2.5M | 22 (12 / 12 / 54) | 14 (11 / 9 / 66) | 3 / 6 / 5 |

The custom 130M VLA (`vla_custom_tokens_reactive`, 10M) was stopped at checkpoint 6 of 10 (the stall detector of
`train_resilient.sh` killed it during a slow save; see Operations), at 5-22 on training phrasings, failing on the
motion (damage and time-outs), not the choice of shoot.

The small policy learns to read the instruction: at 20M, when it cuts a shoot it is the named one about 7 times in 8
with training phrasings (2-9 wrong against 53-67 right; chance is 1 in 2-3). Phrasings it never saw cost it a third of
its successes and multiply the wrong cuts (12-28). Each held-out kind is about a third of the episodes: a new
sentence frame around a known position word is followed nearly as well as a training phrasing (14-24 successes), a new
word for the position much less (7-11), and both new least (3-8), as expected of a word table learned from scratch,
which has no entry for "bottom" or "uppermost". At the budget Qwen could finish
in a day (2.5M samples, about 60 samples/s against 1100), the two are level (21-22 against 22 on training phrasings,
14-18 against 20 held out), and both are still learning the motion (damage and time-outs dominate), so this budget
cannot show whether the pretrained language model generalises better. Answering that needs Qwen at a budget where the
small policy already reads the instruction (it was at 30-40% with training phrasings by 4-6M samples).

## Reasoning in words (Phase 7, stage 1)

Design and code: `tutorial/reasoning-vla.md`. Four task kinds on the step-9 plant, each needing a short chain of
inference that a lookup from instruction words to a shoot cannot do (the best such lookup is right 42-65% of the time):
ordinal ("cut the second shoot from the top"), conditional ("if the flower is red, cut the lowest shoot, otherwise the
highest one"), exclusion ("cut every side shoot except the highest one") and hidden ("read the label in the pot and cut
the shoot it names"; the label often faces away, so the plant must be turned to read it and the answer remembered).
Held-out instructions have new sentence wordings, new combinations of trained words, or both. The scripted expert
solves every kind 99/100 and writes a five-field note at its decision points (see / ask / so / aim / next), whose
sub-goal names the next shoot. 8000 demonstrations with random starts and a tail of 10 (`reason_mix_8k_rs_tail10`).

Two forms, against an end-to-end baseline (100 or 200 layouts, final checkpoints):

| Policy | Training instructions | Held out | Wrong shoot (training / held out) |
|---|---|---|---|
| Baseline: `dp_vit_lang_reactive`, instruction only, 20M (`dp_vit_lang_reactive_reason8k_20m`) | 21/100 | 13/100 | 17% / 31% |
| Plain Qwen VLA, instruction only, 2.5M (`vla_qwen_tokens_reactive_reason8k_2500k`, checkpoint 6) | 23/100 | 23/100 | 36% / 31% |
| Two-level: Qwen3-VL-2B reasoner (`qwen_reasoner_mix8k_600k`, 600k samples) writes the note, the small policy reads its sub-goal (`dp_vit_lang_reactive_subgoal_reason8k_20m_seed43`, 20M) | **133/200** | 66/200 | 7% / 36% |
| The same with the seed-42 fast level | 74/200 | 39/200 | 9% / 30% |
| One model: Qwen writes the note, then its action head reads it (`vla_qwen_reason_reason8k_2500k`, 2.5M) | 14/100 | 13/100 | 4% / 19% |
| The one model acting on the expert's notes | 56/100 | - | 0% |
| The one model acting on the reasoner's notes (hybrid) | 17/100 | 10/100 | 7% / 25% |

Per kind, training instructions (baseline per-kind runs 100 each; two-level from its 200-episode mix):

| Kind | Baseline | Two-level (seed-43 fast level) | Two-level held out |
|---|---|---|---|
| ordinal | 22 | 32/49 | 6/49 |
| conditional | 17 | 47/57 | 35/57 |
| exclusion | 13 | 19/49 | 9/49 |
| hidden | 14 | 35/45 | 16/45 |

On hidden-label plants where the card is out of view when the robot cuts, the two-level policy solves 26/33 and the
baseline 1/11: the note carries what the camera no longer shows. **The text drives the action:** with the sub-goal
swapped for another shoot's, the fast level (seed 42) solves 5/200 and cuts the shoot the wrong note names in 50%; the
one model with swapped notes solves 0/100 and cuts the wrong shoot in 77%. The fast level alone, given the expert's
sub-goals, solves 75/100 (seed 43) and 86/200 (seed 42), so the reasoner costs about 9 points on training
instructions; the fast level's seed decides most of the gap between the two two-level rows. Weak points: held-out
instructions (the reasoner restates a new sentence wording correctly only 32-36% of the time, and on new
combinations restates correctly but works out the wrong shoot), and exclusion, where its sub-goal is right only 28% of
the time because it loses track of which shoots are cut. The one model acts well on good notes but writes poor ones,
and the reasoner's notes do not suit its head (its "aim" field is right 18% of the time, the sub-goal 54%). Continuing the reasoner for 900k more samples (from its 600k weights), with and without paraphrased
training instructions (half the samples get one of 6-8 hand-written paraphrases that use no held-out word), and the
seed-43 fast level, 200 layouts each:

| Reasoner | Training instructions | Held out | Wrong shoot (training / held out) |
|---|---|---|---|
| 600k (above) | 133/200 | 66/200 | 7% / 36% |
| + 900k without paraphrases (`qwen_reasoner_mix8k_600k_cont900k`) | **153/200** | 78/200 | 7% / 36% |
| + 900k with paraphrases (`qwen_reasoner_mix8k_600k_para900k`) | 129/200 | 87/200 | 10% / 38% |

More training alone raises both (153/200 is the best two-level result so far). Paraphrases buy 9 more held-out
successes and cost 24 on the training instructions; held-out instructions stay well below training ones either way,
and wrong cuts on them stay at 36-38%.

## Architecture v2: eyes, a written program, and memory (Phase 7, stage 2)

Design, diagnosis and every number in detail: `tutorial/architecture-v2.md`. The slow level of stage 1 is split in
three: **eyes** (a small ViT trained on the simulator's labels to output one record per part: position, height
order, colour, visible, cut), a **scene memory** that keeps those records across the episode (stable identities
through rotation, the label once read, which shoots are cut), and the **language model as downloaded** (Qwen3-VL-2B,
frozen) writing the instruction as a short typed program (`If`, `Rank`, `Middle`, `Except`, `ReadLabel`, `Cut`) under a
grammar constraint; code runs the program on the memory and hands the fast level the same sub-goal as before. The fast
level is unchanged (`dp_vit_lang_reactive_subgoal_reason8k_20m_seed43`, final averaged weights). 200 layouts per
split; differences under about 15 are within noise.

| Slow level | Training instructions | Held out |
|---|---|---|
| Stage 1: Qwen reasoner writes notes from pixels | 133/200 | 66/200 |
| Stage 1 reasoner given the true scene facts (`--see expert`) | 159/200 | 96/200 |
| v2, the simulator's scene, written program | 166/200 | 138/200 |
| v2, the eyes' scene, written program | 160/200 | 135/200 |
| **v2, the eyes' scene, written program, memory options on** (`--slow_unseen --slow_revoke 3 --slow_give_up 80`) | **169/200** | **148/200** |
| v2, the simulator's scene, the task's own program (ceiling of this fast level) | 169/200 | 154/200 |

What the pieces show:

- **Counting was the stage-1 failure, and the features had it.** The stage-1 reasoner wrote "2 shoots" for 105 of 108
  three-shoot plants. A small typed head on the frozen tower's own 49 tokens reads the three-shoot count in 91% of
  frames; the eyes read the count right in 97-98% of frames over three seeds (98.5-99% with a crop of the plant),
  after 35-44 minutes of training. A loss on what is seen, not on note text, is what was missing.
- **Fine-tuning hurt the language model's language.** As downloaded it writes a program with the right meaning for
  100/100 training and 92/100 held-out instructions; with the stage-1 reasoner's fine-tuned weights, 71 and 60. The
  remaining misses are mostly "leave only the middle shoot and cut the rest".
- **Closed-loop errors that frame accuracy did not show:** an inventory that never completes (a shoot the eyes are
  sure exists but never see: 4-6/200) and a cut seen that did not happen (the eyes were trained on expert frames,
  where shut jaws at a shoot always mean a cut: 3-12/200). The memory options (hold an unseen part, revoke a belief
  after 3 contradicting looks, give up after 80 steps) take v2 on the eyes from 143 to 162 on validation layouts.
- **Under perturbation** (notes / eyes / simulator scene): plate turned mid-task 111 / 126 / 146 of 200, a button
  whose first presses do nothing 83 / 101 / 110. Bounded recovery (retrying a step with no effect) did not help (171
  without, 157-159 with) and stays off.
- **The fast level is now the limit:** the v2 slow level on the eyes is within noise of the simulator's scene, and
  with a perfect slow level the fast level times out in 22/200, 5-8 of them with a correct sub-goal and an arm that
  never moves. On the weaker fast-level seed v2 solves 99/200 (simulator scene) against 74 for the stage-1 notes.
- **Another fast-level seed.** With the seed-44 fast level (`dp_vit_lang_reactive_subgoal_reason8k_20m_seed44`, 83/100
  with the expert's sub-goals) v2 on the eyes solves 169/200 and 145/200 held out (170 and 171 on the simulator's
  scene): the result does not hang on one fast level. With the 1 s memory fast level (seed 42) and the simulator's
  scene, 151/200 on evaluation layouts.
- **A reset for the fast level's wrong first move** (`eval.py --resets 2`). About 20 episodes in 200 start for a
  shoot that faces away, jaws set to cut, without turning the plant; three in four of those are lost, and the
  wrong-shoot cuts come from the same error (an arm that went for a shoot it cannot reach closes on one it can). The
  rule sends the arm back to its start pose when the jaws are set to cut a shoot more than 45 degrees out of reach and
  the plate stands, with a grace of four looks after each cut. All of v2 on the eyes, written program: **180/200 and
  165/200 held out** (single runs; 179 and 160 on average over repeats, see "The headline, reproduced") with the
  seed-43 fast level (169 and 148 without), 175 and 157 with seed 44 (169 and 145); with
  the task's own program 178 and 183, 171 and 174. Wrong-shoot cuts fall from 6-8 per run to 0-1. Single runs of
  200, with the thresholds tuned on seed 43's validation layouts. It does not help the 1 s memory fast level.
- **Eyes trained on the fast level's own frames** cut false "cut" reports from 0.79% to 0.11% of parts in view but
  do not change episodes solved (589 and 621 of 800 against 604 and 628), so the first eyes stay.
- **The stage-1 reasoner at 448 px** (`qwen_reasoner_hires_mix8k_600k_para500k`, continued 500k with paraphrases):
  141/200 and 100/200 held out with the seed-43 fast level, against 133 and 66 at 224 px, below v2 on both.
- **A fast level told its aim** (`dp_vit_lang_reactive_aim_reason8k_20m_seed43`: the sub-goal also says whether the
  shoot is in reach and which way to turn, `eval.py --aim`; trained on half the samples with the aim and half
  without). With the expert's sub-goals it learns faster (76/100 at 4M samples against 26) but ends level (74-82
  against 75-80). In v2 it fixes what it was built for (a button pressed in 99% of the starts that need one against
  85-91%, the short way round in 86-93% against 59-70%, no wrong-shoot cut, no failure to turn) and loses as many
  episodes a new way: 26-30 in 200 time out after turning the plate past the target and round again, or closing the
  jaws beside the shoot (4-9 for the sub-goal fast level). All of v2, eyes, written program: 163/200 and 152/200 held
  out (the sub-goal fast level without resets: 169 and 148); with resets 166 on validation layouts (173-179). The same
  weights not told the aim fall to 112 and 86: one model does not learn both wordings well. Saying "in reach" as soon
  as the shoot is within 25 degrees instead of when the plate rests gave 165-168 against 156-159, within noise. The
  headline configuration stays the sub-goal fast level with resets.
- **The 1 s memory fast level, second seed** (`dp_vit_lang_frames_1s_subgoal_reason8k_20m_seed43`): 135/200 on
  validation layouts and 118 and 105 on evaluation layouts (simulator's scene), 141 with resets, below the seed-43
  sub-goal fast level. A frame from a second earlier does not help a fast level that is strong without it.
- **The 1 s memory fast level told its aim** (`dp_vit_lang_frames_1s_aim_reason8k_20m`, seed 42, final averaged weights,
  200 episodes each), told / not told with the same weights: all of v2 on the eyes, written program, 157/200 and
  158/200 held out against 131 and 118; on the task's own program 171 and 175 against 135 and 125; simulator's scene,
  evaluation layouts 169 and 167 against 134 and 139, validation layouts 180 against 136; with up to two resets 174
  (3 resets in 3 episodes) against 141 (103 resets in 85 episodes). Told the aim it hardly needs a reset, but it does
  not beat the seed-43 sub-goal fast level with resets (180 and 165), so the headline stays.
- **The film** (`reasoning-v2`) now shows that headline configuration (v2 on the eyes, written program, memory options,
  seed-43 sub-goal fast level, up to two resets): five episodes, among them a reset followed by a turn and the cut, and
  a label read, turned away and remembered.
- **The headline, reproduced** (after architecture v3's step 7: the same configuration in v3's code gave 182 and 153).
  The run's own record and the code agree on every setting (the fast level's file, its averaged weights, evaluation
  layouts 1,000,000 to 1,000,199, 8 actions a chunk and 10 flow steps, the eyes' checkpoint, the writer's snapshot,
  prompt and greedy decoding, the memory's options, `--resets 2`), the written programs are the same on all 400
  layouts, and nothing changed since in the simulator, the wordings or v2's slow level. Repeated, 200 episodes each:

  | Code | training wordings | held-out wordings |
  |---|---|---|
  | the published run's (exported and run again) | 180 (published), 181 | 165 (published), 165, 162 |
  | v3's | 182, 178, 175 | 153, 161, 156, 161 |
  | both, every run | **179** on average (175 to 182) | **160** on average (153 to 165) |

  On held-out wordings no layout fails in every run of one code and succeeds in every run of the other, and with the sampler's noise seeded
  per episode (`--noise episode`) the two codes solve 72 and 74 of the same 100 held-out layouts, with only 28 of 100
  episodes alike to the step: rollouts are chaotic, and a run of 200 varies by about 6 either way. The published
  165 is a high draw, not a configuration since lost. **The numbers to quote are 179/200 and 160/200** (the mean of 5
  and 7 runs); the comparisons above, made against single runs, stand.

## Architecture v3: the language, the truth with attributes, the plan (steps 1 to 3)

Design: `tutorial/architecture-v3.md`; what was built and where it departs from the design is under "As built" there.
No GPU. Step 1: v3's language (`CutFrom`, `Then`, `Nothing`, `Take`, `Count`; `tie,any`, `sick,no`, `tag`) beside
v2's, which stays the default of the writer's constraint; stages, equivalence over the orders of cuts, and each
situation's own program (`program.from_scenario`, which selects `env.targets`, in order for `order`, on 300 layouts
of each situation). Step 2: the simulator's truth with a tie, sick leaves and a bud per part, "unreadable" where no
camera's rays reach the place, `+undrawn` for the paired control, and the census. Step 3: the memory's rules for
attributes, the plan over the worlds the unknown facts allow (`program.WorldPlan`), and the supervisor's look, home
move and cut gate, tested with scripted percepts; for v2's programs the decisions are v2's.

**The census (E14)**: the scripted expert on 1000 validation layouts per situation (seeds from 900,000), no images,
a look every 8 control steps; each shoot counts once per attribute (2490 shoots per situation). Readable means a
camera's rays reach the tie's place, a leaf, or the tip and the place of a bud. Starting at the home pose, as v3's
evaluations will start:

| Situation: attribute | Front or wrist, first look | before the first cut | never | Front camera, first look | before the first cut | never |
|---|---|---|---|---|---|---|
| ties: tie | 95.2% | 100.0% | 0.0% | 84.7% | 97.0% | 3.0% |
| sick: sick (sick) | 99.6% | 100.0% | 0.0% | 96.5% | 99.4% | 0.4% |
| sick: sick (healthy) | 100.0% | 100.0% | 0.0% | 97.2% | 98.6% | 1.4% |
| buds: bud (a bud) | 100.0% | 100.0% | 0.0% | 94.0% | 95.8% | 4.2% |
| buds: bud (no bud) | 99.8% | 100.0% | 0.0% | 93.4% | 99.7% | 0.3% |
| prune: tie | 95.1% | 100.0% | 0.0% | 85.0% | 92.9% | 0.9% |
| prune: sick | 100.0% | 100.0% | 0.0% | 97.1% | 99.6% | 0.4% |
| prune: bud | 99.9% | 100.0% | 0.0% | 93.6% | 99.7% | 0.3% |

From the demonstrations' random starts (the expert then solves 721 to 770 of 1000: a start in the plant ends an
episode early, and with it the looks it would have had):

| Situation: attribute | Front or wrist, first look | before the first cut | never | Front camera, first look | before the first cut | never |
|---|---|---|---|---|---|---|
| ties: tie | 87.1% | 96.4% | 3.6% | 81.6% | 91.4% | 8.6% |
| sick: sick (sick) | 95.3% | 98.0% | 2.0% | 93.0% | 96.8% | 3.1% |
| sick: sick (healthy) | 95.1% | 98.3% | 1.7% | 93.3% | 96.5% | 3.5% |
| buds: bud (a bud) | 93.5% | 98.5% | 1.5% | 90.4% | 94.5% | 5.5% |
| buds: bud (no bud) | 92.7% | 96.4% | 3.6% | 89.5% | 95.3% | 4.7% |
| prune: tie | 87.5% | 96.3% | 3.7% | 81.9% | 88.5% | 7.1% |
| prune: sick | 95.3% | 97.6% | 2.4% | 93.3% | 96.6% | 3.4% |
| prune: bud | 92.9% | 96.8% | 3.2% | 89.8% | 95.9% | 4.1% |

"Never" is never while the shoot was on the plant. What it says: from the home pose, with both cameras, 95% to 100%
of attributes can be read at the first look and all of them before the first cut, so on the simulator's scene the
plan's looks will be rare and rungs 3 and 4 will rest on reading, not on looking. The tie is the hardest (95%, its
place hidden by the stem or the flower). The front camera alone misses 3% to 15% at the first look and up to 4.2% for
the whole time a shoot is on the plant: the wrist camera, which sees the plant from above at the home pose, closes
that gap, so the eyes of step 6 need it. From random starts the arm is often in the way: 87% to 95% at the first look
with both cameras, and 1.5% to 3.7% never. The expert solved 995 to 997 of 1000 layouts of each situation from home.

### Step 4's runner, built and measured on CPU (no fast level yet)

`eval.py --slow_level v3` runs v3's slow level over a served fast level: the situation's own program
(`--program gold`), the simulator's scene or its whole state (`--scene truth|full`), a look held for or shown
(`--inspect`), the home move on a verdict, the cut gate at every control step (`--gate`; off, it only records), starts
clear of the plant (`--clear_start`), and a v3 section in results.json by situation, mode, shoots and cuts meant. Two
settings were measured with the scripted expert (`calibrate_v3.py`, validation layouts):

**Starts clear of the plant.** From the demonstrations' random starts the expert touches the flower in a quarter of the
episodes, from poses among the shoots and from poses behind the plant, whose way to the lane in front of it passes the
flower. A start is kept when the gripper is at least 5 cm in front of the stem's axis (toward the robot) and at least
the clearance from it, seen from above; otherwise it is drawn again from the same stream. Expert successes per 100
layouts:

| Clearance | prune | order | nothing_to_do | ties | sick | buds |
|---|---|---|---|---|---|---|
| 0.12 m | 98 | 97 | 98 | 98 | 98 | 98 |
| **0.15 m** (the setting) | 99 | 98 | 100 | 99 | 100 | 100 |
| 0.17 m | 99 | 98 | 99 | 99 | 100 | 99 |
| 0.15 m, 300 more layouts | 294 | 298 | 291 | 297 | 297 | 293 |

**The gate's calibration** (600 expert episodes, 821 cuts): open jaws that shut on a shoot are 2.6 to 4.0 cm from the
stem's axis and 0.3 to 1.8 cm (median 1.0) above where that shoot leaves the stem. With the jaws' height less 1.0 cm
the nearest shoot is the one cut in all 821, within 0.8 cm (the band is 1.75 cm, half the least spacing). Open jaws
that shut for anything else (on the way to a button) are at least 15.7 cm from the axis, so "among the shoots" is
within 8 cm of the stand's axis and below the flower. A closed gripper pressing a button is not shutting jaws.

### E13: v3 over the fast level as it is, on rungs 1 to 4

v3's slow level with each situation's own program (`--program gold`), on the simulator's scene (`--scene truth`: what
the cameras show) or its whole state (`--scene full`: every part and attribute from the first look), over the sub-goal
fast level as it is (`dp_vit_lang_reactive_subgoal_reason8k_20m`, final averaged weights, seed 43 and its repetition
seed 44), every episode from a start clear of the plant, up to two resets, a missing attribute held for
(`--inspect hold`: nothing turns the plate for it), the gate off unless marked. "Look undrawn" is the same episode
with the ties, yellow leaves or buds not drawn (the program and the truth's readings unchanged), so it measures what
seeing them costs the fast level. `sim/pickup/scripts/e13.sh`; 70 runs, 9,450 episodes.

**Validation layouts first** (seed 43; episodes solved of 100 layouts a cell, `order` 50 per mode), to fix the
setting:

| Situation (rung) | The scene | The whole state | The look undrawn | The scene, gate on |
|---|---|---|---|---|
| `prune` | 83 | 89 | | 83 |
| `order` (1), of 150 | 131 | 129 | | 126 |
| `nothing_to_do` (2) | 95 | 98 | | |
| `ties` (3) | **52** | 65 | 85 | |
| `sick` (4) | 91 | 91 | 88 | |
| `buds` (4) | 93 | 94 | 89 | |

**The decisions, taken there:**

- **The gate stays off.** Its rule (architecture-v3.md, rule f) was to keep it where the fast level cuts a shoot its
  sub-goal did not name in more than 2 episodes of 200. Without the gate it did so in none of 250 `prune` and `order`
  episodes (no wrong shoot, no cut out of order). What the gate would have vetoed was mostly jaws shutting between two
  parts or at a shoot already cut or cut in its turn later (`prune`: 86 of 95 such commands, in 22 episodes, 15 of
  them solved), and each veto asks for a reset: with the gate on the resets rise from 18 to 48 in `prune` and episodes
  solved do not (83 and 83; `order` 131 and 126 of 150).
- **The memory's rule for attributes stays "row"**: on the simulator's scene a reading is never wrong, so the rules
  cannot differ here; E17 compares them on the eyes.
- **Ties need the fast level fine-tuned before rung 3** (P8 refuted for ties): with the same layouts, targets and
  readings, drawing the ties takes the fast level from 85 to 52 of 100. The yellow leaves (91 against 88) and the buds
  (93 against 89) cost nothing that 100 episodes can show.

**Evaluation layouts** (episodes solved of 200 a cell; `order` 100 per mode, 300 in all), both fast levels, the
setting above, the gate run as well where E13 asks for it:

| Situation (rung) | Seed 43: the scene | the whole state | the look undrawn | gate on | Seed 44: the scene | the whole state | the look undrawn | gate on |
|---|---|---|---|---|---|---|---|---|
| `prune` | 159 | 167 | | 163 | 169 | 170 | | 157 |
| `order` (1), of 300 | 247 | 246 | | 244 | 245 | 248 | | 223 |
| `order`: from the top down, of 100 | 75 | 82 | | 74 | 80 | 79 | | 67 |
| `order`: from the bottom up, of 100 | 80 | 80 | | 82 | 78 | 77 | | 74 |
| `order`: a pair, of 100 | 92 | 84 | | 88 | 87 | 92 | | 82 |
| `nothing_to_do` (2) | 188 | 197 | | | 188 | 197 | | |
| `ties` (3) | **105** | 124 | 171 | | **60** | 71 | 169 | |
| `sick` (4) | 172 | 178 | 176 | | 165 | 165 | 177 | |
| `sick`, no shoot meant, of 62 | 60 | 60 | 60 | | 60 | 60 | 60 | |
| `sick`, one or more meant, of 138 | 112 | 118 | 116 | | 105 | 105 | 117 | |
| `buds` (4) | 183 | 182 | 186 | | 180 | 189 | 185 | |
| `buds`, no shoot meant, of 54 | 53 | 54 | 53 | | 53 | 54 | 53 | |
| `buds`, one or more meant, of 146 | 130 | 128 | 133 | | 127 | 135 | 132 | |

Why episodes were lost, from the episode records (the scene, both fast levels together):

| Cause | `prune` (400) | `order` (600) | `nothing_to_do` (400) | `ties` (400) | `sick` (400) | `buds` (400) |
|---|---|---|---|---|---|---|
| the fast level out of time on a cut | 43 | 72 | | 176 | 34 | 15 |
| the fast level touched the flower | 19 | 24 | | 9 | 9 | 12 |
| a shoot not meant cut, or cut out of order | | 6 | | 8 | 2 | 2 |
| held for a shoot never seen (the inventory never completes) | 10 | 6 | 18 | 10 | 10 | 8 |
| a look ran out ("cannot see the tie of ..."; where no shoot was meant it is scored solved, below) | | | | 32 | 4 | |
| the home move touched the flower | | | 6 | | 4 | |
| solved | 328 | 492 | 376 | 165 | 337 | 363 |

What E13 shows:

- **Rung 1 carries over: order costs no more than pruning.** 247 and 245 of 300 `order` episodes (82%) against 159
  and 169 of 200 `prune` episodes (80% to 85%), with a slow level that makes no error. P1 holds: `prune` is inside
  140 to 170, and `order` (165 and 163 per 200) is at the top of 120 to 160; chaining sub-goals is not the limit. From
  the top down is the hardest mode (75 and 80 of 100): the highest shoot, first, is next to the flower (11 of 200
  touched it, against 4 from the bottom up), and the fast level cut a lower shoot before the named one in 1 and 3
  episodes of 100 (with one in a pair, the only cuts out of order: 5 of 600).
- **Rung 2: nothing to do is said at once, and lost to two scripted things.** v3 says `Complete` before any sub-goal
  in 191 of 200 `nothing_to_do` episodes (P2's bar on the simulator's scene: 190) and solves 188 (the fast level is
  never asked, so both seeds give the same episodes); with the whole state it says so in 200 and solves 197. The rest:
  9 episodes in which a stub is never seen and the plan holds for it to the end (nothing turns the plate while it
  holds), and 3 in which the home move itself touches the flower (the straight line in joint space from a clear start
  to the home pose passes it; also 2 of 62 `sick` plants with no sick shoot). The reverse error: no `Complete` at the
  first look on a `prune` plant (0 of 400); 5 of 200 on `ties` and 1 of 200 on `buds`, all withdrawn when the shoot
  not yet seen came into view.
- **Rung 3: the ties break the fast level.** 105 and 60 of 200 against 171 and 169 on the same episodes with the ties
  undrawn: seeing a tie costs 66 and 109 episodes (P8 refuted for ties: more than 30). The episodes it loses run out of
  time with the plate turning: in 137 of the 176 of them it turned more than a full turn (2 of 10 with the ties
  undrawn), past the named shoot and round again. It also cut a shoot it was not told to in 8 of 400 episodes (21 of
  400 with the whole state; 1 undrawn). So the fast level is fine-tuned on the looks before rung 3 is reported, as P8
  says.
- **Rung 4: yellow leaves and buds cost the fast level nothing measurable.** `sick` 172 and 165 against 176 and 177
  undrawn; `buds` 183 and 180 against 186 and 185 (P8 holds for them). Plants with no shoot meant are solved in 60 of
  62 (`sick`) and 53 of 54 (`buds`) with both seeds; the cuts are what is lost (`sick` 112 and 105 of 138 plants with a
  shoot meant).
- **What looking costs** (the scene against the whole state): 16 of 200 `ties` layouts need a look at a tie the
  cameras do not show from the clear start, 4 `sick` and 7 `buds`; held for (no fast level can yet show a shoot),
  every one of those looks runs out and ends as `Failed`, "cannot see", as designed. Where no shoot was meant, the
  situations' success rule (no cut, the arm home) scores that `Failed` as solved: 7 `buds` and 2 `sick` episodes of
  200 with each fast level are in the table though v3 gave up on them (without them `buds` 176 and 173, `sick` 170
  and 163). Elsewhere the two oracles are within noise (`prune` 159 and 167, 169 and 170), and `nothing_to_do` loses
  the 9 stubs never seen.
- **The gate, on the evaluation layouts too**, takes away the cuts out of order (4 to 0 from the top down) and costs
  more than it saves: `order` 244 and 223 against 247 and 245, `prune` 163 and 157 against 159 and 169; it doubles the
  resets (`prune` 91 and 108 against 45 and 50) and from the top down the flower is touched more often (24 against
  11). It stays off. On `ties` the fast level's wrong cuts are above the gate's threshold (3 of 100 on validation
  layouts), but the gate was not run there; it is measured again on `ties` after the fine-tuning.
- **What the fast level costs per rung**, against the scripted expert from the same starts (98 to 100 of 100 on each
  situation, above): with the whole state, where the slow level has nothing to find, the fast level solves 84% to 85%
  of `prune`, 82% to 83% of `order`, 98.5% of `nothing_to_do` (all of the loss the home move), 62% and 36% of `ties`,
  89% and 83% of `sick`, 91% and 95% of `buds`. Most of what it loses is time, a cut not made before the episode
  ends, and the rest mostly the flower touched.
- **v2 from the new starts.** v2's slow level on `reason_mix` (the simulator's scene, the task's program, seed 43,
  training instructions, up to two resets) from starts clear of the plant: 170 of 200. From the home pose the same
  fast level solved 169 there without resets, 173 to 179 with them on validation layouts, and 178 with them and the
  eyes (the task's program; 180 with the written one, v2's headline): within about 8 episodes, so v2's behaviour holds
  from the new starts. It loses 20 episodes to a cut not made in time, 5 to a shoot never seen, 3 to the flower and 2
  to a wrong shoot.
- **A miscount found and fixed.** The v3 summary counted the cuts meant of a `sick` or `buds` plant with no shoot meant
  as every shoot on it, as for pruning, which put those episodes among the `Complete` said wrongly; the records'
  scenario fields hold the right number and every count above is from them (`slow_level.SlowLevel.situation` now
  gives 0 there).

70 runs, 9,450 episodes, on one L40S in 2.25 hours of wall time (4 to 24 runs sharing it; the runs' own wall times add
to 27.5 hours).

### After E13: the runner fixed, the ties diagnosed, the fast level fine-tuned on them

Design: architecture-v3.md, "After E13". Three fixes to the runner, each with its tests (v2's runs unchanged): the home
move goes back to the lane in front of the plant, up and across, not in a straight line in joint space
(`--home_move clear`, the default; `line` is E13's); a missing fact, an attribute or a shoot never seen, is looked for
by turning the plate with the expert's press of a button while the slow level looks at every control step
(`--inspect turn`), within the design's bound of one full turn; and an episode whose verdict is `Failed` is not solved,
whatever the situation's rule says (`rule_success` keeps the rule's verdict). Every run below starts clear of the
plant, on the simulator's scene with the task's program, up to two resets, the gate off, on evaluation layouts (seeds
from 1,000,000).

**The fixes, on the cells they touch** (the fast levels as they were; E13's runner, then the fixed one; E13 counted
with a `Failed` verdict as a failure in brackets):

| Situation | Seed 43: E13 | fixed | Seed 44: E13 | fixed | What changed |
|---|---|---|---|---|---|
| `nothing_to_do` | 188 | **200** | 188 | **200** | the 9 stubs never seen found by a turn (9 looks, none ran out); the 3 home moves that touched the flower clear |
| `sick` | 172 (170) | 175 | 165 (163) | 167 | no shoot meant: 62 of 62 with both (E13 60, 58 without the `Failed`); 9 looks, none ran out |
| `buds` | 183 (176) | 183 | 180 (173) | 183 | no shoot meant: 54 of 54 with both (E13 53, 46 without the `Failed`); 13 looks, none ran out |
| `ties` | 105 | 118 | 60 | 64 | the 16 ties hidden from the clear start read after a turn (22 looks, none ran out) |

No episode ends on `Failed` any more in these eight runs. What is left is the fast level's: on `sick` and `buds` time
on a cut (9 to 27 episodes) and the flower touched (3 to 6); on `ties`, the ties.

**The ties, diagnosed.** In 137 of the 176 `ties` episodes E13 lost, the plate turned more than a full turn. Two
questions: is it the ties as things in view, or the sub-goal ("cut the middle shoot") clashing with a shoot that looks
different? The sub-goal's text is the same whatever is drawn, so the runs vary only what is drawn, on E13's episodes
(E13's runner, `ties+undrawn_target`: every tie but the one on the shoot meant; `ties+undrawn_others`: only that one):

| What is drawn | Seed 43 | Seed 44 | lost with more than a full turn |
|---|---|---|---|
| every tie (E13) | 105 | 60 | 45 and 94 |
| only the tie on the shoot meant | 101 | | 53 |
| every tie but the one on the shoot meant | 158 | 170 | 5 and 1 |
| no tie (E13) | 171 | 169 | 1 and 1 |

On plants where every shoot has a tie (mode `colour`), ties on the other shoots alone cost 10 and 1 of 103 (81 and 88
against 91 and 89 undrawn); the tie on the shoot meant costs the rest. And it depends on its colour (E13, both seeds;
episodes solved by the colour of the tie on the shoot meant):

| Tie on the shoot meant | drawn | undrawn |
|---|---|---|
| red (0.85, 0.10, 0.10), the red flower's colour | 13 of 90 | 74 of 90 |
| white | 35 of 104 | 90 of 104 |
| blue | 42 of 98 | 82 of 98 |
| yellow, nearest the plant's own greens and yellows | 75 of 108 | 94 of 108 |

So it is visual and local: given a sub-goal for a shoot that carries a tie, the fast level does not take that shoot
for one in reach and turns the plate on past it, most of all when the tie is red. Not the instruction or the
sub-goal: they are the same text in every row.

**The fine-tune.** `ties_1500_rs_tail10`: 1500 demonstrations of `ties` kept of 2074 tried (the scripted expert from
random starts, a tail of 10, `--park_reset`, seeds from 300,000; 311,670 frames; collected and preprocessed in about 20
minutes with 48 processes, 51 GB of shards), its sub-goal column written as the expert's notes would write it
(`notes.SubgoalWriter`: the shoot the expert goes for, by its position on the plant as found; "stop" in the tail).
The seed-43 fast level fine-tuned from its averaged weights on `reason_mix_8k_rs_tail10` and `ties_1500_rs_tail10`,
0.7 and 0.3 of each batch, with `reason_mix_8k_rs_tail10`'s normalisation, 3M samples, a peak learning rate of 2e-4
with its cosine schedule (`dp_vit_lang_reactive_subgoal_reason8k_ties_ft3m_seed43`, final averaged weights; one hour
on an L40S that evaluations shared). Evaluated on the E13 grid with the fixed runner (`--inspect turn`, the home move
clear), and the fast level as it was under the same runner where step 1 had not re-run a cell:

| Situation (rung) | Seed 43 as it was: E13 | the runner fixed | **fine-tuned on ties** |
|---|---|---|---|
| `prune` | 159 | 164 | 161 |
| `order` (1), of 300 | 247 | 245 | 241 |
| `order`: from the top down, of 100 | 75 | 76 | 77 |
| `order`: from the bottom up, of 100 | 80 | 84 | 77 |
| `order`: a pair, of 100 | 92 | 85 | 87 |
| `nothing_to_do` (2) | 188 | 200 | 200 |
| `ties` (3) | 105 | 118 | **177** |
| `ties`, the look undrawn | 171 | 192 | 191 |
| `ties`, the whole state | 124 | | 179 |
| `sick` (4) | 172 | 175 | 176 |
| `buds` (4) | 183 | 183 | 182 |
| `reason_mix`, v2's slow level | 170 | (v2 unchanged) | 182 |

- **Rung 3 is open.** 177 of 200 `ties` episodes against 118 with the same runner, and 191 with the ties undrawn: a
  tie now costs the fast level 14 episodes in 200, inside P8's 15 (74 under the same runner before the fine-tune; 66
  and 109 in E13). By the colour of the tie on
  the shoot meant: red 41 of 45 (13 before), white 44 of 52, blue 45 of 49, yellow 47 of 54. One lost episode in 23
  turns more than a full turn (44 of 82 before). It cut a shoot not meant in 2 of 200 (8 before): at the gate's
  threshold (more than 2 in 200), so the gate stays off on `ties` too. With the whole state, 179.
- **Nothing regressed.** `order` 241 of 300 against 245 and 247, `sick` 176, `buds` 182, `nothing_to_do` 200, and v2 on
  `reason_mix` 182 of 200 against 170 for the same slow level over the fast level as it was (from the same clear
  starts; per kind 46 of 49 exclusion, 44 of 49 ordinal, 52 of 57 conditional, 40 of 45 hidden): fact 6 did not
  recur, with the old data at 0.7 of each batch, a lower learning rate and 3M samples. `prune` 161 of 200 against
  164 under the same runner. The fine-tuned fast level asks for more resets on `prune` and `order` (80 in 200 `prune`
  episodes against 51; 50, 55 and 44 per 100 `order` episodes by mode against 29, 35 and 27) and solves as many.
- **Single runs of 200.** The `order` modes move by up to 7 in 100 between E13 and the fixed runner, with the same
  fast level and fixes that change little there (one look in 300 episodes): the noise to read the rest against.

Runs: 27 (8 re-runs of the fixed cells, 3 of the diagnosis, 16 of the grid), 4,800 episodes, in
`results/pickup/e13b/`. Two L40S GPUs for 3.3 hours of wall time in all: one for 1.95 hours (the collection's
rendering, the fine-tune's hour, the re-runs and the diagnosis), the other for 1.4 hours (the grid, 15 runs at once);
the runs' own wall times add to 10.3 hours.

### Step 6: the eyes with attributes (E16), the shortcut probe, and v3 on the eyes

Design: architecture-v3.md, "Eyes: four more outputs per part" and "Step 6, as built". The eyes of v2 with three more
outputs per part slot, each with a class for "cannot be read in this view": `tie` (unreadable, none, red, blue,
yellow, white), `sick` and `bud` (unreadable, no, yes), one cross-entropy each, trained from scratch on every frame,
old and new, from the simulator's labels. Every run below is on validation layouts (seeds from 900,000) unless marked,
from the demonstrations' random starts.

**The data.** `scene_tend` (the design's `scene_tend_12k` without `tags`): the scripted expert on each situation from
seeds of its own, every fourth control step and the tail, every episode kept, both cameras and the plant crop, every
frame's truth with attributes: `ties+sized` 2000 episodes (91,348 frames), `sick` 2000 (118,768), `buds+sized` 2000
(120,641), `reason_mix` 3000 (158,821), `prune` 1000 (108,102), `order` 500 (52,645), `nothing_to_do` 500 (8,800);
with v2's `scene_reason_mix_6k` and `scene_prune_2k`, 19,000 episodes and 1,193,168 frames. `+sized` draws a fifth of
the episodes with each tie or bud at a scale of its own, half to twice its drawn size. Validation: `scene_val_tend`,
1100 episodes and 68,716 frames (`ties` and `buds` 300 each, the others 100). About 16 minutes with 64 processes.

**E16: the eyes alone** (final averaged weights; three seeds of the views chosen, front, wrist and the plant crop;
each attribute on its own situation's validation frames, over the parts where it can be read and at the size it is
drawn; "cannot be read" over the parts where it cannot; ECE, the expected calibration error of the probability the
eyes give their class, over every part):

| Eyes | tie (colour) | tie: cannot be read | sick | sick: cannot be read | bud | bud: cannot be read | counted and wrong | ECE: tie, sick, bud | old outputs: three-shoot count, cut, card |
|---|---|---|---|---|---|---|---|---|---|
| front and wrist (`eyes_v3_fw_3m`) | 91.6% (90.6%) | 79.4% | 95.4% | 96.7% | 93.1% | 96.8% | 2.1% to 4.6% | 0.041, 0.021, 0.033 | 99.1%, 99.8%, 99.0% |
| with the plant crop (`eyes_v3_fwp_3m`, seed 42) | 95.4% (95.0%) | 85.9% | 99.0% | 98.2% | 98.2% | 98.3% | 0.5% to 0.7% | 0.026, 0.005, 0.009 | 99.6%, 99.9%, 99.7% |
| the same, seed 43 | 95.6% (95.2%) | 86.9% | 99.2% | 98.3% | 98.7% | 98.4% | 0.2% to 0.4% | 0.033, 0.004, 0.008 | 99.4%, 99.9%, 99.9% |
| the same, seed 44 | 95.2% (94.5%) | 85.3% | 98.3% | 97.9% | 97.8% | 98.3% | 0.7% to 0.9% | 0.026, 0.007, 0.010 | 99.6%, 100%, 99.7% |
| v2's `eyes_vit_fwp_2m` | | | | | | | | | 99.2%, 99.9%, 100% |

"Counted and wrong": of the readings the memory counts (readable, at least 0.7 sure), the share that is wrong. Each run
took 35 to 75 minutes on a shared L40S (1500 to 2500 samples per second alone, 700 beside another run and evaluations).

- **The old outputs hold.** On `scene_val_reason_mix` the three-shoot count, cut and the card read 99.6%, 99.9% and
  99.7% (`eyes_v3_fwp_3m`) against 99.2%, 99.9% and 100% for `eyes_vit_fwp_2m`: within the half point step 6 asks.
- **P3 is half met.** Sick is read on 99% (P3: 97%) and a bud on 98% with the crop (97%) and 93% from the two
  cameras (85% to 93%); "cannot be read" on 98% for both. The tie falls short: its colour on 95% of the parts where
  it can be read (98% asked), and "cannot be read" on 86% (95% asked): a tie whose place the truth calls hidden is
  often partly in view, and its band is 6 pixels wide. The refutation P3 names (a bud under 90% with the crop) did
  not happen, so the narrower crop was not needed for the design; it was built for the small-object test below.
- **Calibrated where it counts.** The probability the eyes give is close to how often they are right (ECE 0.03 for
  the tie, under 0.01 for sick and bud), but not between 0.7 and 0.99, where the memory counts a reading: a tie said
  with 0.7 to 0.9 is right in 68% of the parts, with 0.9 to 0.99 in 89% (99.7% above 0.99, where 72% of them are).
  A higher `p_min` for the tie is a lever not yet tried.

**The small-object test.** Ties are drawn at `TIE_SCALE` 1.8 because at their true size they are 2 to 3 pixels wide in
the 224-pixel front image; a bud is about 5 by 10. Two questions: does the eyes' accuracy hold at the true size, and
which view reads how small. The eyes above were trained mostly at the drawn size, so their accuracy falls away from it
in both directions (the plant crop alone reads a tie's colour at 82% at its true size, 97% at 1.8, 85% at 3.6): that
measures the training data as much as the image. For a clean measure:

- `+wide`: every tie or bud of every episode drawn at a scale of its own, a quarter to twice its drawn size in 13 steps
  (ties 0.45 to 3.6 times their true size, buds 0.25 to 2): `scene_tend_ties_wide` and `scene_tend_buds_wide`, 2000
  episodes each (90,936 and 120,660 frames), validation 300 each, from the same seeds as `scene_tend`;
- the narrower crop of the design's third set of views (`--crop4`, `plant4`): the front camera at four times the size,
  about 0.85 mm per pixel, the 224-pixel window around the plant cut out;
- eyes that look through one view each, trained on the same frames (2M samples, tie and bud only), each learning
  "cannot be read" where its own view cannot read the attribute (the truth says which camera can; for the narrower
  crop, the front camera inside its window, which leaves out about a fifth of the buds' places);
- scored on the parts its view can read: a tie read right with its colour where there is one, a bud said "yes" where
  there is one.

Two seeds per view, averaged (2M samples each; validation `scene_val_ties_wide` and `scene_val_buds_wide`, 300 + 1000
episodes each from seeds 900,000 and 910,000, about 2,000 to 8,000 readable part-frames per scale and view; the
pixel sizes are the front camera's at 224, twice that in the plant crop and four times in the narrower crop):

| A tie's colour, by scale against its true size | 0.45 to 0.54 | 0.64 to 0.76 | **0.9 to 1.07** | 1.27 to 1.51 | 1.8 to 2.14 (drawn) | 2.55 to 3.6 | ECE |
|---|---|---|---|---|---|---|---|
| tie band in the 224-pixel front image | 1.5 to 1.8 px | 2.1 to 2.5 px | **3.0 to 3.6 px** | 4.2 to 5.0 px | 6.0 to 7.1 px | 8.5 to 12 px | |
| front, 224 | 37.2% | 73.1% | **83.2%** | 86.5% | 89.3% | 88.5% | 0.14 |
| wrist, 224 | 53.9% | 66.8% | **69.5%** | 73.7% | 71.5% | 69.1% | 0.03 |
| plant crop, 2x | 69.1% | 87.0% | **93.5%** | 93.4% | 94.2% | 94.1% | 0.07 |
| narrower crop, 4x | 74.1% | 90.9% | **94.8%** | 93.3% | 93.6% | 91.2% | 0.06 |

| A bud said "yes", by scale against its true size | 0.25 to 0.35 | 0.42 to 0.5 | 0.59 to 0.71 | **0.84 to 1.0** | 1.19 to 1.41 | 1.68 to 2.0 | ECE |
|---|---|---|---|---|---|---|---|
| bud in the 224-pixel front image (across) | 1.3 to 1.8 px | 2.1 to 2.5 px | 3.0 to 3.5 px | **4.2 to 5.0 px** | 5.9 to 7.1 px | 8.4 to 10 px | |
| front, 224 | 42.4% | 54.4% | 61.2% | **74.8%** | 84.3% | 90.4% | 0.14 |
| wrist, 224 | 70.0% | 72.1% | 74.4% | **77.7%** | 78.6% | 73.7% | 0.01 |
| plant crop, 2x | 40.2% | 66.4% | 82.3% | **94.7%** (97.3% at 1.0) | 95.1% | 97.6% | 0.09 |
| narrower crop, 4x | 38.3% | 77.8% | 89.5% | **95.6%** | 96.0% | 96.9% | 0.06 |

- **True size fails at 224 and works on the crop.** A true-size tie's colour (0.9 to 1.07 times, 3 to 3.6 pixels
  wide in the front image) is read on 83% of the parts the front camera can read, on 93.5% in the plant crop and on
  94.8% in the narrower crop; a true-size bud (1.0) on 78% from the front image, 96% to 97% in the crops.
- **The smallest scale read reliably** (95%, and as well at every larger scale): a bud from 0.84 times its true size
  in the narrower crop (95.0% there, 95.6% over 0.84 to 1.0), from about its true size in the plant crop (97.3% at 1.0,
  95.1% over 1.19 to 1.41), never from the front image (90% at twice its size) or the wrist camera. A tie at no scale
  in any view: the crops level off at 92% to 95% from 0.9 times its true size up (the narrower crop from 0.76, 92.7%,
  with a dip to 89% at 2.5), the front image at 85% to 90% from its true size up, so above the true size what limits
  the tie is not pixels. The same ceiling is in the main eyes (95% at the drawn size): it is the edge of "cannot be
  read", where a tie whose place the truth calls hidden or seen is half in view.
- **The wrist camera reads at about 70% whatever the size**: what its rays reach is mostly far off and from above,
  until the hand is at the shoot. It is in the eyes for the parts the front camera cannot see (the census), not for
  small things.
- **What the views cost**: the narrower crop gains on the plant crop only below the true size (a bud at 0.59 to 0.71:
  89.5% against 82.3%; a tie at 0.64 to 0.76: 90.9% against 87.0%) and leaves about a fifth of the buds' places out
  of its window. The plant crop is the view that the eyes need for true-size things; the narrower crop is the one
  for things smaller than these.

With the main runs' eyes trained on true-size ties (`scene_tend_ties` drawn again at 1.0, everything else as
above), the front and wrist cameras read a true-size tie's colour in 85% of the parts, and with the plant crop 93%
(`eyes_v3_fw_true_3m`, `eyes_v3_fwp_true_3m`, on the fixed-scale probe sets): the same picture with the views
together. A true-size tie is out of reach of 224 pixels, and with the crop within a point or two of the crop's
ceiling.

**The shortcut probe** (the simulator's scene, the task's program, evaluation layouts, 200 episodes each,
`eval.py --swap_target`: the slow level names another shoot than the one the situation means, chosen per seed). The
fine-tune's data mixed `colour` (every shoot tied) and `one` (only the shoot meant tied), so the fine-tuned fast
level might have learned "cut the tied shoot":

| | Mode `one`, sub-goal for an untied shoot | Mode `colour`, sub-goal for a shoot with another colour |
|---|---|---|
| fine-tuned on ties (seed 43): cut the shoot named | **176** | 177 |
| ... cut the tied shoot the situation meant | 2 | 4 |
| as it was (seed 43): cut the shoot named | 180 | 101 |
| ... cut the tied shoot the situation meant | 2 | 5 |

No shortcut: sent to an untied shoot on a plant with one tie, the fine-tuned level cuts the shoot named in 176 of 200
and the tied one in 2, as the level before the fine-tune does (180 and 2). In `colour` mode it cuts the shoot named in
177 (101 before: the ties on the shoot named stopped it, as diagnosed). So the fine-tune was not redone.

**Cut precision**: where the gripper's centre was, from the shoot's axis as grown, at the control step that cut it
(`cut_places`, evaluation layouts, the simulator's scene, the task's program):

| | cuts | across the shoot: median | mean | 90th percentile | along it from the stem: median |
|---|---|---|---|---|---|
| the scripted expert, `prune` | 501 | 5.9 mm | 6.2 mm | 9.5 mm | 34.6 mm |
| the scripted expert, `ties` | 197 | 5.8 mm | 6.0 mm | 9.7 mm | 34.2 mm |
| as it was, `prune` | 451 | 7.9 mm | 8.5 mm | 14.4 mm | 33.3 mm |
| fine-tuned on ties, `prune` | 437 | 8.2 mm | 8.9 mm | 15.6 mm | 33.5 mm |
| fine-tuned, `ties`, `one` mode swapped (untied shoot) | 176 | 7.8 mm | 8.3 mm | 13.9 mm | 34.3 mm |
| fine-tuned, `ties`, `colour` mode swapped (tied shoot) | 177 | 10.5 mm | 11.1 mm | 18.4 mm | 33.9 mm |
| fine-tuned, `ties` on the eyes | 173 | 9.8 mm | 10.6 mm | 17.6 mm | 33.8 mm |

Both fast levels cut about 2 mm further from the shoot's axis than the expert (whose jaws close 2.6 to 4.0 cm out
along it, as the gate's calibration found), and the fine-tune did not change that on `prune` (8.2 against 7.9). On a
shoot with a tie it closes about 2.5 mm further off (10.5 against 7.8): the tie, at `TIE_AT` on the shoot, is where
the jaws would go.

**v3 on the eyes** (`--scene eyes` with `eyes_v3_fwp_3m`, the task's program, the fine-tuned fast level, up to two
resets, the gate off, `--inspect turn`). On validation layouts first, to choose the views and the memory's rule:

| Situation | front and wrist, "row" | with the crop, "row" | "last" | "angles" | "sticky" |
|---|---|---|---|---|---|
| `prune` | 78 | 78 | | | |
| `order`, of 150 | 127 | 117 | | | |
| `nothing_to_do` | 99 | 99 | | | |
| `ties` | 77 | 85 | 81 | 81 | 87 |
| `sick` | 75 | 86 | 83 | 82 | 89 |
| `buds` | 68 | 89 | 77 | 74 | 82 |
| a wrong shoot cut or `Complete` said wrongly, ties+sick+buds | 43 | 19 | 27 | 13 | 15 |

- **The crop stays**: 260 of 300 on the three situations that read attributes against 220, and half the attribute
  errors in the memory (26 episodes against 81); `order` (no attribute) 117 against 127 of 150, inside the noise of
  50-episode cells.
- **The memory's rule stays "row"** (three readings in a row, as v2's): 260 of 300, "sticky" (a first value from a row,
  a change only from two angles) 258, "last" 241, "angles" (a row whose readings span 30 degrees) 237. "Angles"
  cuts the false completes from 13 to 3 but turns the plate for 392 looks against 42 and runs out of time in 46
  episodes;
  "sticky" halves the false completes and more than doubles the wrong cuts on `buds` (7 against 3). The
  rules were compared on these layouts before the evaluation layouts were run.

Then the evaluation layouts, against E13b (the same fast level and runner on the simulator's scene):

| Situation (rung) | simulator's scene (E13b) | **the eyes** | difference | attribute misread (episodes) | wrong shoot cut | `Complete` said wrongly |
|---|---|---|---|---|---|---|
| `prune` | 161 | 154 | -7 | 3 | 0 | 0 |
| `order` (1), of 300 | 241 | 239 | -2 | 6 | 4 | 2 |
| `order`: from the top down, of 100 | 77 | 78 | +1 | | | |
| `order`: from the bottom up, of 100 | 77 | 77 | 0 | | | |
| `order`: a pair, of 100 | 87 | 84 | -3 | | | |
| `nothing_to_do` (2) | 200 | 199 | -1 | 1 | 0 | 0 |
| `ties` (3) | 177 | 170 | -7 | 23 | 3 | 11 |
| `sick` (4) | 176 | 162 | -14 | 14 | 0 | 13 |
| `buds` (4) | 182 | 166 | **-16** | 19 | 9 | 4 |
| `reason_mix`, v2's slow level | 182 | 176 | -6 | | | 1 |
| `reason_mix`, v2's slow level with v2's eyes (`eyes_vit_fwp_2m`) | | 177 | | | | |

- **P5 holds on rungs 1 to 3 and misses rung 4 by one episode.** `buds` loses 16 (P5 allows 15), `sick` 14. The
  episodes lost to perception are the attribute's: on `buds` 9 wrong shoots cut, 2 false `Complete` and 2 out of time
  with a bud misread; on `sick` 10 `Complete` said with a sick shoot left; on `ties` 11 `Complete` said and 3 wrong
  shoots cut. The rest (out of time, the flower touched) is about as often as on the simulator's scene.
- **No regression where no attribute is read**: `prune`, `order` and `nothing_to_do` within 7, v2's `reason_mix`
  176 against 182 on the simulator's scene, and 177 with v2's own eyes: the new outputs cost the old task nothing.
- **What reads wrong**: the memory held a wrong attribute at some look in 7% to 12% of the episodes of the three
  situations (14 to 23 of 200), each for a median of 13 to 20 looks: the eyes are wrong in runs, not in single
  frames, which three readings in a row do not filter. On `buds` most of these start at the first look, from the
  clear start (median control step 27); on `ties` and `sick` after 120 to 165 control steps, with the arm at the
  plant, states the expert's frames show less: what step 7's frames from the fast level's own rollouts are for.

Runs: 18 perception datasets (the 14 of `scene_tend` and its validation in 16 minutes with 64 processes, the true-size
ties, the 4 wide sets of the small-object test in 18 minutes), 17 eyes runs (9 on everything, 8 one-view), 39
closed-loop runs and 5,400 episodes in `results/pickup/e16/`. Two L40S GPUs for 4.9 hours of wall time each (9.8
GPU-hours held), shared by the eyes' training, the collections' rendering and up to 9 evaluations at once.

### Step 5: the program writer for v3's language (E15)

Design: architecture-v3.md, "The program language" and "Step 5, as built". The frozen Qwen3-VL-2B of v2's writer
(not fine-tuned) writes v3 programs (`CutFrom`, `Then`, `Take`, `Count`, `Nothing`, `tie,any`, `sick,no`) under v3's
grammar constraint, greedily, with a description of the language construct by construct and sixteen worked examples
in pairs (`program_writer_v3.py`); v2's writer, its prompt and its numbers are unchanged. It is scored alone, without
images, on 100 tasks per situation and split drawn as the situations draw them (two or three shoots, the ties, sick
shoots and buds): `prune` and `nothing_to_do` (one instruction, the task's own), `order`, `ties`, `sick`, `buds` in
their training and held-out sentence frames, and the compositions of rung 5: a first set of 12 (24 instructions) that
supplies the examples' constructs, and a held-out set of 8 new combinations in frames of their own (16 instructions).
The task's own program is the one the closed loop runs (`program.from_scenario`'s). Flags as v2's: format (it parses),
exact (its text is the task's), meaning (equivalent in v3: the same sequences of cuts on every plant), resolved (the
same sequences of cuts on the plant drawn). Each distinct instruction is written once (the output depends on nothing
else).

**Two prompts.** The first (16 examples, set A) was run, its errors on training instructions read, and the description
and examples revised once (the second): "the middle one" had been written `Rank(2,top)`, "the highest first, then the
next one down" as two cuts, and sick and bud with the wrong value. Nothing was changed on the held-out errors. Meaning
of 100 (resolved in brackets where it differs):

| Writer | training frames (of 700) | held-out frames (of 400) | held-out compositions | prune, nothing_to_do | order train / held out | ties | sick | buds | compositions, first set |
|---|---|---|---|---|---|---|---|---|---|
| first prompt, A, 16, constrained | 560 (585) | 205 (209) | 67 (86) | 100, 100 | 56 (76) / 78 (79) | 100 / 78 (81) | 63 / 0 | 67 / 49 | 74 (79) |
| **second prompt, A, 16, constrained** | **580 (610)** | **215** | **56 (77)** | 100, 100 | 68 (88) / 88 | 100 / 78 | 66 / 0 | 67 / 49 | 79 (89) |
| second, A, 16, free | 580 (597) | 215 | 56 (77) | 100, 100 | 68 (75) / 88 | 100 / 78 | 66 / 0 | 67 / 49 | 79 (89) |
| second, A, 8 (first of each pair), constrained | 391 (441) | 201 (216) | 47 (68) | 0, 0 | 52 (73) / 74 (89) | 100 / 78 | 100 / 0 | 100 / 49 | 39 (68) |
| second, B, 16, constrained | 407 (436) | 234 (250) | 65 (79) | 0, 0 | 74 (81) / 83 | 100 / 49 (65) | 100 / 53 | 67 / 49 | 66 (88) |

Free writing parses in 1180 of 1200 (20 `order` tasks: a `Then` of three statements written flat, `Then(a,b,c)`, and
programs run together); constrained always. Asked twice (second prompt, A and B, the slow level acting only when the two
programs are equivalent), of 1200 tasks: the two agree on 721, of which 151 are both wrong; of the 479 where they
disagree, 281 had a right first program (blocked) and 198 a wrong one (stopped); the first writer alone runs 349 wrong
programs. Set B cannot hold the prune instruction (the sets are disjoint and it has one wording), and the writer then
writes `Cut(Filter(tie,any,All()))` for it, so asking twice blocks every `prune` and `nothing_to_do` episode. It is not
used. A probe that let the model think first (up to 512 tokens, then the program under the constraint) wrote 3 of the
first 9 distinct training instructions wrong, as without it, at one to two minutes per instruction on the shared GPU,
and was stopped.

- **P4 is refuted.** Meaning on 83% of training frames (95% asked), 54% of held-out frames (85% asked) and 56% of
  held-out compositions (75% asked); P4's refutation (under 70 held out in new frames) says the examples come first,
  and one revision raised the training frames by 20 and the held-out frames by 10.
- **What it gets wrong is polarity and order, not form.** "cut the sick shoots, keep the healthy ones" is written
  `sick,no` (34 of 100 `sick` training tasks), "keep the buds, cut the other shoots" `bud,yes` (33 of 100), though that
  sentence is one of the sixteen examples with its program; every held-out `sick` frame ("the unhealthy shoots have to
  go", "snip off the ailing branches and spare the healthy ones") is written `sick,no`; "the highest first, then the
  next one down" is two cuts. The 2B model copies the program of the example whose words are nearest, and the pairs,
  meant to teach the difference, put a near sentence with the other program beside each one.
- **The constraint changes almost nothing** (as in v2): the free writer writes the same programs where both parse.
  Sixteen examples beat eight by 189 training tasks, most of it the prune instruction, which is the sixteenth example.

**All of v3 with the written program** (the eyes `eyes_v3_fwp_3m`, the fast level fine-tuned on ties, the second
prompt, set A, 16 examples, constrained, once; evaluation layouts, 200 per cell, `order` 100 per mode; the same setting
as step 6's "v3 on the eyes", whose task-program column is copied here). Written: episodes whose program means the
task's (v3 equivalence, computed from the records):

| Situation | the task's program (step 6) | **the written program** | written right | solved with a wrong program |
|---|---|---|---|---|
| `prune` | 154 | **160** | 200 | 0 |
| `order`, of 300 | 239 | **215** | 226 | 33 |
| `order`: from the top down | 78 | 57 | 43 | 24 |
| `order`: from the bottom up | 77 | 78 | 100 | 0 |
| `order`: a pair | 84 | 80 | 83 | 9 |
| `nothing_to_do` | 199 | **199** | 200 | 0 |
| `ties` | 170 | **168** | 200 | 0 |
| `sick` | 162 | **125** | 149 | 1 |
| `buds` | 166 | **121** | 136 | 5 |
| held-out frames: `order`, of 300 | (239) | **220** | 283 | 0 |
| held-out frames: `ties` | (170) | **147** | 146 | 19 |
| held-out frames: `sick` | (162) | **2** | 0 | 2 |
| held-out frames: `buds` | (166) | **94** | 98 | 10 |

The task's program does not read the words, so its held-out-frame cells are its training-frame ones (in brackets).

- **P5 holds where the writer is right and fails where it is not.** `prune`, `nothing_to_do` and `ties` are within 6
  of the task's program (the writer is right on all of them); `order` loses 24 (one sentence frame of "from the top
  down" in three is written as two cuts; on a two-shoot plant that is the same and 24 of them are solved anyway),
  `sick` 37 and `buds` 45: the third of their training frames written with the wrong value cuts the healthy shoots or
  the buds (29 and 35 wrong cuts against 0 and 9). In held-out frames `sick` is lost whole (every program `sick,no`).
- **Where the program is right, the closed loop is the task program's**: among the episodes with a right program the
  share solved matches step 6's (`sick` 124 of 149, `buds` 116 of 136). What the writer costs is its own meaning
  errors, one sentence frame at a time, since an instruction is written the same way in every episode.

### Step 7: retraining on the fast level's own rollouts (the fast level and the eyes), and calibration

Design: architecture-v3.md, "Step 7, as built". Two retrainings from the fast level's own rollouts under v3, one for
each part whose errors E13b and step 6 measured, each tried on validation layouts first, then the E13 grid on
evaluation layouts. Every run below: the task's program, starts clear of the plant, up to two resets, `--inspect
turn`, the gate off.

**The fast level, on takeover demonstrations from its own rollouts.** The fast level fine-tuned on ties (seed 43)
drives under its sub-goals (the column the situations' demonstrations carry, `notes.SubgoalWriter`), from starts clear
of the plant, and the scripted expert takes over where it drifts (`collect.py --takeover_subgoals`): when its open jaws
come within 3.5 cm of the middle of the named shoot's cut zone (with probability 0.5 per shoot; the expert then
finishes that cut from where the hand is, without backing out, `ScriptedExpert.finish_cut`), when the plate has
carried the named shoot within 10 degrees of its reach and on past it by 25 degrees while still turning away (the
expert turns it back), or at a step drawn from 0 to 700, whichever comes first. Only the expert's part is recorded
(not its back-out), with a tail of 10, only when it succeeds; layouts from seeds 610,000 to 650,000:

| Situation | kept of attempts | frames | handed over at a cut | at an over-turn | at the drawn step | the expert failed after the handover |
|---|---|---|---|---|---|---|
| `prune` | 400 of 456 | 155,492 | 155 | 37 | 208 | 27 (16 flower) |
| `order` | 400 of 447 | 156,944 | 166 | 24 | 210 | 13 |
| `ties` | 400 of 561 | 48,607 | 138 | 40 | 222 | 15 (115 solved before any handover) |
| `sick` | 400 of 642 | 108,111 | 126 | 38 | 236 | 170 (165 flower: its way home from a takeover pose) |
| `buds` | 400 of 655 | 95,611 | 136 | 27 | 237 | 174 (164 flower) |
| all (`takeover_tend_2k`) | 2000 of 2761 | 564,765 | 721 | 166 | 1113 | |

The fast level was fine-tuned from the ties fine-tune's averaged weights on `reason_mix_8k_rs_tail10`,
`ties_1500_rs_tail10` and `takeover_tend_2k` (0.6, 0.15, 0.25 of each batch, the old normalisation), 3M samples at a
peak learning rate of 2e-4, as the ties fine-tune (`dp_vit_lang_reactive_subgoal_reason8k_ties_tk_ft3m_seed43`, final
averaged weights; one hour). The simulator's scene, the task's program:

| Situation | validation: ties fine-tune | validation: **takeover fine-tune** | evaluation: ties fine-tune (E13b) | evaluation: **takeover fine-tune** |
|---|---|---|---|---|
| `prune` | 79 | 85 | 161 | 163 |
| `order`, of 150 / of 300 | 118 | 124 | 241 | 244 |
| `nothing_to_do` | 100 | 100 | 200 | 200 |
| `ties` | 94 | 88 | 177 | 171 |
| `sick` | 87 | 90 | 176 | 178 |
| `buds` | 94 | 90 | 182 | 182 |
| `reason_mix`, v2's slow level | | | 182 | 175 |
| all situations (validation, of 650) | 572 | 577 | | |
| cut precision, across the shoot: median (validation) | 8.3 mm | **9.0 mm** | 8.2 mm (`prune`, step 6) | 8.7 mm (`prune`) |
| wrong shoots cut (validation; evaluation, all situations) | 4 | 3 | 6 | 6 |
| episodes lost with more than a full turn (validation) | 26 of 78 | 30 of 73 | | |

- **No gain, and the cut is no closer.** On validation layouts the takeover fine-tune solves 577 of 650 against 572,
  within noise, and on evaluation layouts every cell is within 7 of E13b's (`reason_mix` 175 against 182). The jaws
  close further from the shoot's axis, not nearer (median 9.0 mm against 8.3 on the same validation episodes; the
  expert's 5.9), and over-turning is as before (30 lost episodes with more than a full turn against 26). The fast
  level as it was stays. No control fine-tune on the old data alone was run, so whether the takeover data or a second
  fine-tune moved the cut out is not separated.
- **Where the handovers came.** Drift was found in 755 of 2761 attempts at a cut and 167 at an over-turn: an over-turn
  past 25 degrees happens in about one rollout in sixteen; the cuts handed over show the expert's last 25 to 40
  frames from the fast level's own approach, a small part of a batch (0.25 of it is takeover data, of which those
  frames are a fraction).

**The eyes, on the fast level's own rollouts** (the design's step 7). The fast level fine-tuned on ties ran under v3
on the eyes (`eyes_v3_fwp_3m`, the task's program) on `ties`, `sick` and `buds` from seeds 700,000 to 722,000 (layouts
used nowhere else) with `eval.py --record_scene`: 1998 episodes (702, 651, 651; 1670 solved), 190,756 frames, every
fourth control step with the plant crop and the simulator's truth. The eyes were trained again from scratch on every
frame of step 6 and these (1.38M frames; front, wrist and the plant crop, 3M samples, seed 42, as `eyes_v3_fwp_3m`:
`eyes_v3_fwp_roll_3m`). On the expert's validation frames they read as before (tie 95.1%, sick 98.5%, bud 97.8% on
their own situations, against 95.4%, 99.0%, 98.2%; the three-shoot count 99.7%, cut 99.99%, the card 98.8% on
`scene_val_tend_reason`); in closed loop they misread far less.

**Calibration.** One temperature per attribute, fitted on the validation frames (`eyes_calibrate.py`: least NLL,
"cannot be read" a class like the others): 1.23 (tie), 1.24 (sick), 1.19 (bud) for `eyes_v3_fwp_3m`, 1.25, 1.22, 1.22
for the new eyes. It lowers the expected calibration error over all parts (tie 0.009 to 0.003) and the readings the
memory counts that are wrong only from 0.30% to 0.24% (tie): over all frames the eyes were not far from calibrated,
and a misreading that lasts is said with confidence.

On validation layouts (the fast level fine-tuned on ties; 100 episodes a cell; "misread": episodes in which the memory
held a wrong attribute at some look):

| Eyes | `ties` | `sick` | `buds` | of 300 | wrong shoots cut | `Complete` said wrongly | misread |
|---|---|---|---|---|---|---|---|
| `eyes_v3_fwp_3m` (step 6) | 85 | 86 | 89 | 260 | 6 | 13 | 26 |
| the same, with its temperatures | 88 | 87 | 82 | 257 | 8 | 8 | 32 |
| **`eyes_v3_fwp_roll_3m`** | **92** | **92** | **91** | **275** | **0** | **3** | **10** |
| the same, with its temperatures | 92 | 85 | 88 | 265 | 1 | 4 | 11 |

The temperatures do not help in closed loop and are not used; the rollout eyes are. On evaluation layouts, with the
fast level fine-tuned on ties (the same as step 6's "v3 on the eyes" and E13b's):

| Situation | the simulator's scene (E13b) | the eyes of step 6 | **the rollout eyes** | misread: step 6 / rollout | wrong shoots | `Complete` said wrongly |
|---|---|---|---|---|---|---|
| `prune` | 161 | 154 | **157** | 3 / 0 | 0 / 0 | 0 / 0 |
| `order`, of 300 | 241 | 239 | **242** | 6 / 1 | 4 / 1 | 2 / 2 |
| `nothing_to_do` | 200 | 199 | **198** | 1 / 2 | 0 / 0 | 0 / 0 |
| `ties` | 177 | 170 | **179** | 23 / 6 | 3 / 3 | 11 / 1 |
| `sick` | 176 | 162 | **172** | 14 / 7 | 0 / 1 | 13 / 2 |
| `buds` | 182 | 166 | **180** | 19 / 9 | 9 / 2 | 4 / 1 |
| `reason_mix`, v2's slow level | 182 | 176 | **177** | | | |

- **Perception now costs at most 4 episodes in 200 on any situation** (`ties` 179, `sick` 172, `buds` 180 against
  177, 176 and 182 on the simulator's scene; 170, 162 and 166 with step 6's eyes; `prune` 157 against 161): P5
  holds on every rung with the task's program. The
  misreads that lasted 13 to 20 looks were states the expert's frames do not show; with 190,000 frames of the fast
  level's own states they fall by half to three quarters, the wrong cuts on `buds` from 9 to 2 and the false
  `Complete` on `ties` and `sick` from 24 to 3.
- **Nothing regressed**: `order`, `nothing_to_do` and v2's `reason_mix` (177 against 176) are as they were.
- **The wrong cuts on `buds` were the eyes', not the fast level's.** All 9 of step 6's came after the memory held a
  budding shoot as "no bud" (the record's `attributes_wrong`), and on the simulator's scene the fast level cuts a shoot
  not meant in at most 2 of 200 `buds` episodes.

Runs: 9 recording runs (1998 episodes), 5 takeover collections (2761 attempts), one fine-tune, one eyes run, two
temperature fits, 12 validation and 18 evaluation closed-loop runs for step 7 (about 5,800 episodes), 14 for step 5
(2,600 episodes) and the writer alone (8 configurations), in `results/pickup/step5/`, `results/pickup/e15/` and
`results/pickup/step7/`. GPUs 6 and 7 of an L40S machine were held for 2.5 and 2.2 hours of wall time (4.7 GPU-hours), shared by up to 16 runs at once.

### After step 7: the writer fine-tuned with LoRA, and the fast level on a frozen DINOv2 encoder

Design: architecture-v3.md, "After step 7, as built". The two parts that step 7 left weakest: the program writer
(meaning on 83% of training instructions, 54% of held-out frames, 56% of held-out compositions; `sick` 125 and `buds`
121 with written programs) and the fast level's cut (8.2 mm from the shoot's axis against the expert's 5.9, and 26 to 30
of 650 validation episodes lost turning the plate on past a full turn).

**The writer: thinking first, and LoRA on program writing.** Scored alone exactly as E15 (100 tasks per situation and
split, seed 0, the second prompt, examples A, 16, constrained; the base run reproduces E15's report row for row). The
writer of v2 and E15 is already the Qwen3-VL-2B **Thinking** checkpoint, made to answer at once with an empty think
block; the Instruct checkpoint is not in the machine's cache, and nothing was downloaded. So "thinking" is the same
checkpoint let to reason first (up to 2048 tokens, greedily or sampled at Qwen's 0.6 / top-p 0.95 / top-k 20 for
thinking, reasoning in batches of 16 instructions; only the program after `</think>` is held to the grammar). LoRA is
the same model with low-rank adapters (rank 16, alpha 32, on q, k, v, o, gate, up and down of the 28 language-model
layers, 17.4M parameters, the base frozen; `writer_tune.py`) trained on program writing alone, with the same prompt as
at test time: 2191 instructions written from templates and synonyms of every situation's training tasks (prune, the
three orders, ties of each colour and any tie, sick and healthy, with and without a bud, in both polarities: "keep the
healthy shoots and trim every other shoot"), the first set of compositions said in other words (never recombined), and
v2's training tasks in its frames and training paraphrases. Kept out, and tested (`check_excluded`,
`test_writer_tune.py`): every held-out instruction of v3 and v2, every word that only held-out instructions use (45,
from "snip", "branch", "spare", "unhealthy" to "to", "of", "each", "only") and every two-word sequence that only they
use, and every program equivalent to a held-out composition's (v3's eight and v2's five). Two epochs, learning rate
1e-4, batches of 8, 548 steps in 41 minutes on a shared GPU; the loss is on the program and the end of the turn only.

Meaning of 100 tasks (resolved on the plant drawn in brackets where it differs):

| Writer | training (of 700) | held-out frames (of 400) | held-out compositions | order train / held out | ties held out | sick train / held out | buds train / held out | compositions, first set | seconds per instruction |
|---|---|---|---|---|---|---|---|---|---|
| E15: as downloaded, no thinking | 580 (610) | 215 | 56 (77) | 68 (88) / 88 | 78 | 66 / 0 | 67 / 49 | 79 (89) | 0.7 |
| thinking first, greedy | 566 (586) | 181 (239) | 60 (75) | 77 (85) / 58 (73) | 72 | 66 / 0 (28) | 67 / 51 (66) | 56 (68) | 15.6 |
| thinking first, sampled | 386 (432) | 212 (238) | 67 (79) | 58 (84) / 89 (91) | 72 | 100 / 0 (9) | 68 (76) / 51 (66) | 60 (72) | 22.3 |
| **LoRA on program writing** | **700** | **382 (392)** | **64 (86)** | 100 / 82 (92) | **100** | **100 / 100** | **100 / 100** | 100 | 0.5 |

v2's test of its own writer (25 tasks per kind and split, v2's prompt with eight examples, v2's grammar): 100 and 92
of 100 as downloaded, **100 and 100 with the adapters** (the misses were "keep the middle one" in new wordings and an
"unless" read backwards). Nothing of v2 regressed.

- **Thinking does not fix polarity.** Greedy, 82 of 106 instructions ran out of 2048 tokens in a loop of "wait, no";
  sampled, 66 did, and the one prune instruction was written `Cut(Except(All(),ReadLabel()))`, so every `prune` and
  `nothing_to_do` task was lost. On held-out `sick` frames both still write `sick,no`. It costs 20 to 30 times the
  time and is not used.
- **The adapters fix polarity and the situations' held-out wordings**: every training task, and of the held-out frames
  `ties`, `sick` and `buds` 100 of 100 each (78, 0, 49 before), so "the unhealthy shoots have to go" and "spare the
  budding branches and snip the rest" are read right with none of their words or word pairs seen. What is left: one
  held-out order frame of two ("remove the middle branch before the lowest branch", 12 of 30 pair tasks against 18
  as downloaded: "before" is a word it never saw, and it writes one cut or `CutFrom`), and held-out compositions at 64
  (P4 asks 75): "two of the shoots have to go, whichever" is `Cut(All())`, "begin at the bottom and remove each branch
  that has no bud" loses its order, an "unless" and a "should" lose their condition. The training loss is near zero
  within the first epoch; these are what templates of other tasks cannot teach.
- **A verifier was not built.** The gap left on rungs 1 to 4 is one sentence frame; the compositions' gap is rung 5's,
  which no closed loop runs yet (step 9). A verifier that reads the program back in words would ask the same 2B model
  to judge the polarity it got wrong before.

**v3 on the eyes with the written program** (the rollout eyes `eyes_v3_fwp_roll_3m`, the fast level fine-tuned on
ties, evaluation layouts, 200 a cell, `order` 100 a mode; the adapters' writer against the writer as downloaded, run
again on these eyes where it writes any wrong program, and the task's program of step 7):

| Situation | the task's program (step 7) | as downloaded | **LoRA writer** | written right: as downloaded / LoRA | wrong shoots cut: as downloaded / LoRA |
|---|---|---|---|---|---|
| `prune` | 157 | (157) | **166** | 200 / 200 | 0 / 0 |
| `order`, of 300 | 242 | 224 | **257** | 226 / 300 | 4 / 0 |
| `order`: from the top down | 78 | 61 | 86 | 43 / 100 | 0 / 0 |
| `order`: from the bottom up | 79 | 75 | 84 | 100 / 100 | 0 / 0 |
| `order`: a pair | 85 | 88 | 87 | 83 / 100 | 4 / 0 |
| `nothing_to_do` | 198 | (198) | **198** | 200 / 200 | 0 / 0 |
| `ties` | 179 | (179) | **173** | 200 / 200 | (3) / 5 |
| `sick` | 172 | 130 | **168** | 149 / 200 | 30 / 3 |
| `buds` | 180 | 125 | **177** | 136 / 200 | 38 / 3 |
| held-out frames: `order`, of 300 | (242) | 230 | **213** | 283 / 253 | 15 / 19 |
| held-out frames: `order`, a pair | (85) | 72 | 62 | 83 / 53 | 14 / 18 |
| held-out frames: `ties` | (179) | 152 | **173** | 146 / 200 | 33 / 7 |
| held-out frames: `sick` | (172) | 3 | **171** | 0 / 200 | 128 / 2 |
| held-out frames: `buds` | (180) | 80 | **175** | 98 / 200 | 72 / 2 |

In brackets: cells where the writer as downloaded writes the task's program on every task, whose runs are the task
program's.

- **With the adapters the written program costs nothing measurable on rungs 1 to 4**: every cell is within 7 of the
  task's program, in training frames and in held-out ones, except the held-out pair frame. `sick` goes from 130 to 168
  and `buds` from 125 to 177; in held-out frames `sick` from 3 to 171, `buds` from 80 to 175 and `ties` from 152 to
  173. The wrong cuts that a wrong polarity made (30 and 38; 128 and 72 held out) are gone.
- **The held-out pair frame** costs 10 episodes against the writer as downloaded (62 against 72), the one place where
  it is worse: "remove the X branch before the Y branch" is half the time written as one cut.
- **These adapters are v3's writer from here on** (`--writer_lora`, `PICKUP_WRITER_LORA`).

**The fast level on the frozen DINOv2 encoder.** The recipe of the seed-43 sub-goal fast level
(`dp_vit_lang_reactive_subgoal_reason8k_20m`: one frame per camera, the sub-goal, 20M samples from the start, peak
learning rate 5e-4) with the frozen DINOv2-B (registers) patch tokens at 224 pixels in place of its own ViT
(`dp_dinov2_lang_reactive_subgoal`; the 1 s configuration of step 8 needs data preprocessed with the frames a second
back, which the reasoning data is not), on `reason_mix_8k_rs_tail10` and `ties_1500_rs_tail10` at 0.7 and 0.3 of each
batch as the ties fine-tune mixed them, the old normalisation; seeds 43 and 42
(`dp_dinov2_lang_reactive_subgoal_reason8k_ties_20m_seed43`, `_seed42`; final averaged weights). 690 samples a second
alone on an L40S, 440 beside the writer's runs: 9 hours each. Against the ViT fast level fine-tuned on ties (seed 43,
E13b and step 7), the task's program, every run as step 7's:

| | ViT, fine-tuned on ties | **DINOv2, seed 43** | DINOv2, seed 42 |
|---|---|---|---|
| validation layouts, the simulator's scene, of 650 | 572 | **611** | 574 |
| `prune` / `order` of 150 / `nothing_to_do` / `ties` / `sick` / `buds` (validation) | 79 / 118 / 100 / 94 / 87 / 94 | 91 / 135 / 100 / 98 / 93 / 94 | 82 / 121 / 100 / 94 / 84 / 93 |
| cut, across the shoot: median (90th percentile), validation | 8.3 (14.9) mm | 7.9 (13.8) mm | 8.6 (16.6) mm |
| episodes lost, and of them with more than a full turn (validation) | 78, 26 | 39, 7 | 76, 20 |
| **evaluation, the simulator's scene**: `prune` | 161 | **180** | 177 |
| `order`, of 300 | 241 | **281** | 259 |
| `nothing_to_do` | 200 | 200 | 200 |
| `ties` | 177 | **190** | 187 |
| `sick` | 176 | 172 | 161 |
| `buds` | 182 | **192** | 184 |
| v2's `reason_mix` (v2's slow level, clear starts) | 182 | 180 | 174 |
| cut: median, all situations | 8.2 mm (`prune`, step 6) | 8.3 mm | 8.8 mm |
| lost, of 1300; with more than a full turn | 163; 44 | 85; 19 | 132; 30 |
| **evaluation, the rollout eyes**: `prune` | 157 | **181** | 170 |
| `order`, of 300 | 242 | **262** | 249 |
| `nothing_to_do` | 198 | 198 | 198 |
| `ties` | 179 | **194** | 190 |
| `sick` | 172 | 169 | 156 |
| `buds` | 180 | **190** | 174 |
| v2's `reason_mix` | 177 | **193** | 180 |
| cut: median | 8.3 mm | 8.5 mm | 8.6 mm |
| lost, of 1300; with more than a full turn | 172; 54 | 106; 21 | 163; 37 |

v2 in its headline configuration (the eyes `eyes_vit_fwp_2m`, v2's written program, the memory's two options, up to two
resets; `reason_mix` in training and held-out wordings, 200 evaluation layouts), run in this code over each fast level:
v2's own fast level (the seed-43 ViT, not fine-tuned on ties) 182 and 153 (the published run: 180 and 165; over 5
and 7 repeats in both codes 179 and 160 on average, see "The headline, reproduced" in v2's section), DINOv2 seed 43
175 and 164, seed 42 169 and 156.

- **The cut is no closer.** The jaws close 7.9 to 8.8 mm from the shoot's axis on every set of layouts, as the ViT
  fast level's 8.2 to 8.3, against the expert's 5.9. Neither a pretrained encoder nor the takeover data of step 7 moves
  it, so it is not set by what the encoder lets the policy see; where it is set (the action head, the demonstrations'
  own spread of placements, the control rate) is not separated here.
- **Over-turning falls by half or more.** Episodes lost with the plate turned more than a full turn: 7 and 20 against
  26 on validation layouts, 19 and 30 against 44 of 1300 on the simulator's scene, 21 and 37 against 54 on the eyes.
  Seed 43 loses half as many episodes as the ViT fast level in all (85 against 163 on the scene).
- **Seed 43 is better on every rung but `sick`, seed 42 is close to the ViT's.** On the rollout eyes seed 43 solves
  1194 of 1300 situation episodes against 1128 (seed 42: 1137); `sick` is the one situation where both seeds are
  below the ViT's (169 and 156 against 172), with more lost turning. The two seeds differ by 57 episodes, as much as
  seed 43 differs from the ViT: the gain is not yet a property of the encoder alone.
- **v2's headline does not move** (175 and 164 against 182 and 153 in the same code): on `reason_mix` from v2's own
  starts the fast levels are within the seeds' spread; from v3's clear starts with v3's eyes seed 43 solves 193
  against 177.
- **The seed-43 DINOv2 fast level is v3's fast level from here on**, chosen on validation layouts (611 against 572 and
  574). Whether it keeps step 8's robustness to light on the reasoning tasks is not measured here.

**v3 whole, with both changes** (the adapters' writer, the rollout eyes, the seed-43 DINOv2 fast level; evaluation
layouts, 200 a cell, `order` 100 a mode), against step 5's written-program run (the writer as downloaded, step 6's
eyes, the ViT fast level fine-tuned on ties) and the task's program on the rollout eyes over the ViT (step 7):

| Situation | step 5: written | step 7: the task's program | **written, adapters, DINOv2** | written right | wrong shoots cut | lost with more than a full turn |
|---|---|---|---|---|---|---|
| `prune` | 160 | 157 | **186** | 200 | 0 | 1 |
| `order`, of 300 | 215 | 242 | **276** | 300 | 1 | 10 |
| `nothing_to_do` | 199 | 198 | **197** | 200 | 0 | 1 |
| `ties` | 168 | 179 | **194** | 200 | 1 | 0 |
| `sick` | 125 | 172 | **172** | 200 | 2 | 4 |
| `buds` | 121 | 180 | **189** | 200 | 1 | 4 |
| held-out frames: `order`, of 300 | 220 | (242) | **245** | 253 | 15 | 10 |
| held-out frames: `ties` | 147 | (179) | **195** | 200 | 0 | 0 |
| held-out frames: `sick` | 2 | (172) | **175** | 200 | 0 | 4 |
| held-out frames: `buds` | 94 | (180) | **187** | 200 | 3 | 0 |

- **v3 with a written program now beats the task's program of step 7 on every situation but `nothing_to_do` (197
  against 198) and `sick` (level)**, in training and in held-out frames: of 2600 episodes 2016 solved against 1451 with
  step 5's writer. All but one held-out frame are read right; what is left is that frame (the held-out pair, 66 of
  100, 14 wrong shoots) and the fast level's own losses.
- The cut is where it was (median 8.4 mm over 3098 cuts).

Runs: two fast levels (20M samples each, 9 hours each), one adapter training (41 minutes), the writer alone in four
configurations (v3) and two (v2), 2 validation and 4 evaluation grids of the fast levels (7,300 episodes), 6 v2
headline runs (1200), and 39 closed-loop runs with written programs (6,800 episodes), in
`results/pickup/v3fix/`. GPUs 6 and 7 of an L40S machine were held for 11.5 and 11.7 hours of wall time (23.2
GPU-hours), 18.1 of them training the two fast levels beside the rest.

### The cut, diagnosed: where the fast level's 8 mm come from

Every fast level tried closes its jaws 7.9 to 8.8 mm from the shoot's axis, the expert 5.9 mm, and neither a
pretrained encoder nor takeover data moved it. Diagnosed first, cheaply, with the DINOv2 seed-43 fast level
(`sim/pickup/cut_diag.py`: the simulator and the fast level in one process, `prune` on validation layouts from clear
starts; the scripted expert chooses the shoot and turns the plate; each cut measured as `cut_places` measures it, and
the offset also split in the hand's frame: along the closing jaws, which close vertically, and across them).

**(c) The expert's own cut is a consistent target.** Its set-point is always on the shoot's axis (0.2 to 0.7 mm in its
commands over the last 5 cm), at a point drawn from 31 to 39 mm out along it. Where its hand really is when the shoot
is cut (200 episodes, 488 cuts): 5.8 mm median, 6.2 mean, 9.8 at the 90th percentile, almost all of it along the
closing jaws (standard deviation 4.1 mm; 0.8 mm across them): the hand still settling toward the set-point when the
jaws shut (it closes once within 12 mm of it, and the cut comes 3 control steps later). Two runs of the expert agree
to 0.1 mm. So 5.9 mm is the floor this expert's demonstrations teach, and the right thing to compare with.

**(a) Perception or control: the expert drives, then hands the arm to the fast level** at a distance from the middle
of the shoot's cut zone, with the jaws open and the sub-goal of that shoot (`--mode handover`, 150 episodes each, the
first cut of each episode):

| Handed over | cuts | across the shoot: median | mean | 90th percentile | spread along the jaws (sd) | across the jaws (sd) |
|---|---|---|---|---|---|---|
| the expert alone | 488 | 5.8 mm | 6.2 | 9.8 | 4.1 | 0.8 |
| at 1.5 cm | 148 | 5.7 mm | 6.0 | 9.5 | 4.1 | 1.0 |
| at 3 cm | 147 | 5.8 mm | 6.1 | 9.5 | 4.0 | 1.5 |
| at 6 cm | 149 | 6.0 mm | 6.3 | 9.7 | 4.4 | 1.3 |
| at 10 cm | 149 | 6.4 mm | 6.7 | 10.4 | 4.8 | 1.4 |
| as soon as the shoot is chosen and in reach (two runs) | 147, 143 | 8.1, 7.4 mm | 8.3, 7.5 | 14.5, 13.6 | 7.2, 6.3 | 2.9, 2.5 |

- **From the expert's state 6 cm out the fast level cuts as well as the expert** (6.0 mm against 5.8), from 10 cm
  nearly (6.4). The last centimetres, the closing and what the 224-pixel cameras show there are not the limit.
- **The error is made on the fast level's own way in, before 10 cm, and never corrected.** Where its hand passes 6 cm
  from the cut zone, on its own approach: along the jaws (height) a standard deviation of 6.8 mm against the expert's
  4.2, across them 5.4 against 0.7, and its pointing 3.1 degrees from square across the shoot on average, 11.7 at the
  90th percentile, against 0.0. From there to the cut it keeps the height error (correlation 0.93, slope 0.93 between
  the offset at 6 cm and at the cut) and the angle, and takes out only a third of the sideways error. The expert's
  demonstrations never show a correction there: its line of approach is set 13 to 15 cm out and followed straight.
- **Open loop, at the expert's own states** (60 episodes), the fast level's chunks are where the expert's commands are
  to 2.5 to 3.5 mm over the 8 actions executed within 5 cm of the cut zone (4.1 from 5 to 8 cm), and the hand they lead
  to is 2.2 to 2.8 mm from the axis (the expert's 0.2 to 0.7); 8 chunks drawn at the same state lie 1.8 to 2.1 mm
  apart. Small next to the 6 to 7 mm the
  closed loop adds: the gap is compounding error on states the demonstrations do not cover.

**(b) Inference settings near the cut** (handed over as soon as the shoot is chosen, 150 episodes each): 8 actions
executed per chunk 8.1 and 7.4 mm (two runs; the noise between runs is about 0.7 mm); 4 actions 7.7; 2 actions 8.4 (4
episodes damaged); 8 chunks drawn per look and averaged 7.7; 4 actions and 8 chunks averaged 7.8; 30 flow steps instead
of 10 breaks the policy (13.4 mm, 68 of 150 episodes damaged; it was trained and always run with 10). No setting moves
the cut beyond the noise: the error is not in how the chunks are sampled or executed.

**(d) Resolution: the encoder sees the error; the policy does not act on it.** The expert approached along its line
moved by up to 10 mm up or down and sideways (300 `prune` episodes, 2191 frames where its hand passed 10, 6 and 3 cm
from the cut zone; `sim/pickup/cut_probe.py`), and a ridge regression on the frozen DINOv2-B patch tokens of one image,
fitted on four fifths of the episodes, read the offset of the shoot's axis in the hand's frame on the rest:

| View (224 pixels to the encoder) | along the jaws (height), sd 6.6 mm | across them, sd 2.5 mm | along the shoot, sd 6.3 mm |
|---|---|---|---|
| wrist | 1.6 mm at 10, 6 and 3 cm | 0.7 to 0.8 | 1.9 to 2.2 |
| wrist rendered at 448, its middle kept (twice the pixels) | 1.2 to 1.3 | 0.5 to 0.6 | 1.7 to 2.2 |
| front | 4.4 to 4.6 | 2.1 to 2.2 | 3.9 to 4.0 |

  The wrist image at 224 pixels already tells the height of the jaws against the shoot to 1.6 mm from 10 cm out, a
  quarter of the fast level's 6.8 mm error there; twice the pixels takes 0.3 to 0.4 mm off that. And handed the arm at
  10 cm on a line moved 6 mm up or down (150 episodes), the fast level keeps 93% of the offset to the cut (the slope
  of the offset at the cut on the offset at the handover; 0.94 when handed over at 1 cm, where no correction is
  possible): it does not correct an error its encoder can read. So no high-resolution crop was trained: the limit is
  what the policy learned to do with what it sees (its demonstrations never correct the line), not the pixels.

**The fix tried: demonstrations that show the correction (DART-style, quiet near the cut).** `collect.py
--action_noise 0.02 --action_noise_quiet_cm 3`: the expert's executed joint targets get a smooth random offset
(standard deviation 0.02 rad, correlation 0.9 a step), its own commands are recorded as the actions, and no fresh noise
is added within 3 cm of an uncut shoot's cut zone or with the jaws commanded shut (`ActionNoise.calm`), so the offset
dies away and the demonstrations show the hand brought back onto the line before the cut. The size was chosen with the
expert alone (80 `prune` episodes each):

| Expert with noise | solved | damaged | at 6 cm: sd along the jaws | pointing (mean, 90th pct) | its cut: median |
|---|---|---|---|---|---|
| none | 196 of 200 | 0 | 4.2 mm | 0.0, 0.0 degrees | 5.8 mm |
| 0.01 rad, everywhere | 63 | 17 | 6.4 | 0.7, 1.5 | 8.1 |
| 0.01 rad, quiet within 3 cm | 70 | 5 | 6.1 | 0.7, 1.4 | 6.3 |
| **0.02 rad, quiet within 3 cm** | 53 | 13 | **10.1** | 1.3, 2.5 | 6.9 |
| 0.02 rad, everywhere | 21 | 42 | 10.0 | 1.4, 2.7 | 8.7 |
| 0.03 rad, quiet within 3 cm | 37 | 20 | 14.4 | 2.0, 4.1 | 6.7 |
| 0.03 rad, everywhere | 2 | 58 | 14.5 | 1.9, 3.7 | 9.6 |

Noise of 0.02 rad pushes the hand off its line of approach by more than the fast level's own errors (10.1 mm at 6 cm
against 6.8), and quiet near the cut the expert still cuts at 6.9 mm: only successful episodes are kept, with the clean
commands as labels. 3000 `reason_mix` demonstrations from random starts (seeds from 400,000, 4758 attempted, 867,122
frames: `reason_mix_3k_rs_tail10_dart02q3`). The DINOv2 seed-43 fast level fine-tuned from its averaged weights for 3M
samples at a peak learning rate of 2e-4 on `reason_mix_8k_rs_tail10`, `ties_1500_rs_tail10` and these (0.45, 0.2,
0.35 of each batch, the old normalisation: `dp_dinov2_lang_reactive_subgoal_reason8k_ties_dart_ft3m_seed43`), and as
the control the same fine-tune without them (0.7, 0.3: `..._ctrl_ft3m_seed43`), which step 7 lacked.

**Result** (the DART fine-tune against the fast level as it is and the control fine-tune):

| | DINOv2 seed 43 | control fine-tune | **DART fine-tune** |
|---|---|---|---|
| handed over as soon as the shoot is chosen (150): cut, median (mean, 90th pct) | 8.1, 7.4 (8.3, 7.5; 14.5, 13.6) mm | 7.3 (7.7, 12.3) | 7.3 (7.4, 11.6) |
| a 6 mm height error handed over at 10 cm: kept at the cut | 93% | | 75% |
| validation layouts, the simulator's scene, of 650 | 611 | 614 | 608 |
| cut on validation: median (mean, 90th pct) | 7.9 (8.4, 13.8) mm | 7.8 (8.2, 13.6) | 7.6 (7.8, 12.6) |
| v3 whole (LoRA writer, rollout eyes, written programs; evaluation layouts, the 14 cells above), of 2600 | 2016 | | 1990 |
| ... cut over all its cuts: median (mean, 90th pct) | 8.4 (8.7, 14.2) mm | | 8.0 (8.1, 12.4) |
| v2's `reason_mix` (v2's slow level, clear starts): the simulator's scene / the rollout eyes | 180 / 193 | | 189 / 189 |

v3 whole, cell by cell for the DART fine-tune (against DINOv2 seed 43): `prune` 181 (186), `order` 264 of 300 (276),
`nothing_to_do` 198 (197), `ties` 195 (194), `sick` 171 (172), `buds` 184 (189); held-out frames `order` 251 (245),
`ties` 195 (195), `sick` 164 (175), `buds` 187 (187).

- **The demonstrations of the correction help a little and not enough.** The fine-tune now takes out a quarter of a
  height error from 10 cm (75% kept against 93%) and narrows the spread: the mean cut 0.4 to 0.6 mm nearer and the 90th
  percentile 1.2 to 1.8 mm nearer, on validation layouts and on all 3060 cuts of v3 whole. The median moves 0.3 to 0.4
  mm, the same as the control fine-tune moves it in the handover test, and stays 8.0 against the expert's 5.9.
- **No success is gained** (608 against 611 on validation, 1990 against 2016 of 2600 in v3 whole, within noise of
  14 cells; `reason_mix` level). By the rule set for this change (kept only if the cut is clearly closer and nothing is
  lost) **the DART fine-tune is not adopted**: v3's fast level stays the DINOv2 seed-43 one.
- **Inference settings and resolution are ruled out, and so is the encoder**: what the cut needs is a policy that
  corrects its line from what the wrist camera shows, which these demonstrations teach weakly at 35% of the batches for
  3M samples. A stronger dose (DART demonstrations as most of the data, noise that reaches nearer the cut, a 20M run
  from the start) is the next step (run next: `dart8k`, below); a scripted correction from the simulator's truth would
  only hide it.

Runs: 29 diagnosis runs (`cut_diag.py`: 3840 episodes; `cut_probe.py`: 300), one DART collection (3000 kept of 4758,
11 minutes on 48 processes), two fine-tunes (3M samples each, 84 and 79 minutes beside the rest), two validation
grids (1300 episodes), v3 whole over the DART fine-tune (2600) and `reason_mix` (400), in `results/pickup/cutdiag/`,
`results/pickup/v3fix/fast/` and `results/pickup/v3fix/writer_loop/lora_dart43/`; with the v2 reproduction below
(10 runs, 1800 episodes), GPUs 6 and 7 of an L40S machine were held for 3.4 hours of wall time each (6.8
GPU-hours).

### The cut: corrective demonstrations as most of the data, from the start (`dart8k`)

The next step above, run. 5000 more DART demonstrations by the same recipe (`reason_mix` from random starts, seeds from
420,000, 7819 attempted, 1,463,017 frames: `reason_mix_5k_rs_tail10_dart02q3`), so 8000 in all (2.33M frames). The
DINOv2 sub-goal fast level trained from the start for 20M samples at a peak learning rate of 5e-4, as
`dp_dinov2_lang_reactive_subgoal_reason8k_ties_20m`, on `reason_mix_8k_rs_tail10` 0.25, `ties_1500_rs_tail10` 0.15 and
the two DART sets 0.225 and 0.375 (corrective demonstrations 0.6 of each batch; the old normalisation), seeds 43 and 42
(`dp_dinov2_lang_reactive_subgoal_dart8k_20m_seed43`, `_seed42`, final averaged weights; 8 hours 9 minutes each, side by
side). Measured as the fine-tunes were, against the DINOv2 fast levels of the same seeds:

| | DINOv2 seed 43 | **`dart8k` seed 43** | DINOv2 seed 42 | **`dart8k` seed 42** |
|---|---|---|---|---|
| handed over as soon as the shoot is chosen (150): cut, median (mean, 90th pct) | 8.1, 7.4 (8.3, 7.5; 14.5, 13.6) mm | **6.8** (6.6, 10.0) | 7.9 (8.9, 15.5) | **6.2** (6.5, 10.8) |
| a 6 mm height error handed over at 10 cm: kept at the cut | 93% | **48%** | 96% | **49%** |
| validation layouts, the simulator's scene, of 650 | 611 | 609 | 574 | **612** |
| cut on validation (878 / 881 / 837 / 882 cuts): median (mean, 90th pct) | 7.9 (8.4, 13.8) mm | **7.0** (7.1, 10.8) | 8.6 (9.3, 16.6) | **6.6** (6.7, 10.7) |
| v3 whole (LoRA writer, rollout eyes, written programs; 14 cells), of 2600 | 2016 | 1958 | | 1994 |
| ... cut over all its cuts: median (mean, 90th pct) | 8.4 (8.7, 14.2) mm | **7.0** (7.2, 10.9) | | **6.7** (6.9, 10.9) |
| v2's `reason_mix` (v2's slow level, clear starts): the simulator's scene / the rollout eyes | 180 / 193 | 186 / 193 | 174 / 180 | 188 / 189 |

v3 whole cell by cell, `dart8k` seed 42 (seed 43; DINOv2 seed 43): `prune` 183 (179; 186), `order` 268 of 300 (266;
276), `nothing_to_do` 198 (197; 197), `ties` 190 (186; 194), `sick` 172 (165; 172), `buds` 187 (184; 189); held-out
frames `order` 248 (237; 245), `ties` 186 (188; 195), `sick` 178 (167; 175), `buds` 184 (189; 187).

**Height against sideways and depth** (the user's question: "does it move badly in z?"). The jaws close vertically
(within about 1 degree), so the offset of the gripper's centre from the shoot's axis splits into height (along the
closing jaws), sideways (horizontal, across the jaws) and depth (horizontal, the way the hand points). Standard
deviations, handed over as soon as the shoot is chosen (150 episodes each; the expert alone, 150):

| | at 10 cm: height / sideways | at 6 cm | at 2 cm | **at the cut: height / sideways / depth** | height's share of the squared distance |
|---|---|---|---|---|---|
| the expert | 4.2 / 0.8 mm | 4.2 / 0.7 | 4.2 / 0.7 | **4.1 / 0.8 / 3.6** | 48% |
| DINOv2 seed 43 | 7.7 / 8.5 | 6.8 / 5.4 | 6.4 / 2.8 | **6.3 / 2.5 / 4.4** | 55% |
| DINOv2 seed 42 | 9.7 / 9.1 | 9.4 / 6.2 | 6.9 / 3.1 | **8.0 / 3.3 / 4.7** | 62% |
| `dart8k` seed 43 | 7.8 / 7.7 | 5.3 / 4.2 | 5.0 / 1.7 | **4.9 / 1.6 / 4.2** | 47% |
| `dart8k` seed 42 | 6.9 / 7.8 | 5.5 / 4.3 | 5.2 / 1.7 | **5.0 / 1.4 / 3.9** | 51% |

- **Yes, height (z) is the worst axis, and it is the one the old fast levels never corrected.** At the cut their height
  spread is 6.3 and 8.0 mm, against 2.5 and 3.3 sideways and 4.4 and 4.7 in depth; height is 55 to 62% of the squared
  distance. On the way in the sideways error is as large as the height error at 10 cm (8.5 and 9.1 mm) but is taken
  out on the way (to 2.5 and 3.3 at the cut); the height error is not (7.7 to 6.3, 9.7 to 8.0), and an injected 6 mm
  height error is kept at 93 to 96%.
- **Part of the height error is the expert's**: it, too, cuts about 5 mm off the axis in height (the median of the
  absolute height offset 5.0 mm, standard deviation 4.1, against 0.8 sideways), its hand still settling along the
  closing jaws when they shut; the fast levels inherit that bias (median of the absolute height offset 4.2 to 5.5 mm in
  every run). What the old fast levels add on top is spread: 6.3 to 8.0 mm against 4.1.
- **The `dart8k` fast levels correct height on the way in**: half of an injected 6 mm error is gone at the cut (48 and
  49% kept), the height spread falls from 6.3 and 8.0 to 4.9 and 5.0 mm (the expert's 4.1), sideways from 2.5 and 3.3 to
  1.6 and 1.4 (the expert's 0.8). Height stays the largest component, as it is for the expert.

- **The cut is clearly closer, on both seeds and every measure**: the median 6.2 and 6.8 mm against 7.4 to 8.1 when
  handed over, 6.6 and 7.0 against 7.9 and 8.6 on validation layouts, 6.7 and 7.0 against 8.4 over v3 whole's 3000
  cuts; the 90th percentile 10 to 11 mm against 13.6 to 16.6. That is 0.9 to 2.0 mm nearer, about half of what lay
  between the old fast levels and the expert (5.8).
- **Success**: on validation layouts 612 and 609 of 650 against 611 and 574; on v3 whole 1994 and 1958 of 2600
  against 2016 (seed 42 within noise; seed 43 58 fewer, mostly `ties` and held-out frames, with 45 episodes lost turning
  past a full turn against 34); `reason_mix` 188 and 186 against 180 and 174 on the scene, 189 and 193 against 180 and 193 on the eyes.
- **Kept** (the rule: the median clearly drops): **`dart8k` seed 42 is v3's fast level from here on**, chosen on
  validation layouts (612 against 609); the DINOv2 seed-43 fast level stays the baseline the tables above cite.
- What is left of the cut: the expert's own 5.8 mm (its hand settling in height when the jaws shut) bounds what its
  demonstrations can teach; the last 1 mm against it is the spread in height. A closer cut now needs a better expert
  (close only once the hand has settled), not a better fast level.

Runs: one DART collection (5000 kept of 7819, 18 minutes on 48 processes), two fast levels (20M samples, 8 hours 9
minutes each, side by side), 6 diagnosis runs (900 episodes), 2 validation grids (1300 episodes), v3 whole over each
(5200) and `reason_mix` (800, the two on the eyes run again after running out of GPU memory beside v3 whole), in
`results/pickup/cutdiag/dart20m/`, `results/pickup/v3fix/fast/` and `results/pickup/v3fix/writer_loop/lora_dart8k_s4*/`.
GPUs 6 and 7 of an L40S machine were held from the collection to the last evaluation, 9.8 hours of wall time each,
and 0.4 more for the rerun (20.4 GPU-hours). Afterwards deleted: the weights of the fast levels not kept from this
phase (the control and DART fine-tunes, `dart8k` seed 43, the fine-tunes' init file) and both DART datasets (their
shards, 121 GB; `collect.py --action_noise 0.02 --action_noise_quiet_cm 3 --seed 400000 / 420000` rebuilds them). Kept:
`dart8k` seed 42 and the DINOv2 seed-43 and seed-42 fast levels the tables cite.

## Overfitting check

The question: are we overfitting? Answered from what is already on disk (no new runs): the training logs, the
per-checkpoint evaluations and the tables above, one axis at a time.

**Loss.** No held-out loss has ever been logged: the trainer supports one (`val_dataset_manifest`,
`val_every_n_checkpoints`), but the manifest is empty in every run's config. Training loss (mean over the last fifth of
each checkpoint) falls smoothly and flattens with the cosine: paired DINOv2 0.044 at checkpoint 1 to 0.016 at 10,
from-scratch 1 s ViT 0.046 to 0.014, the 40M run 0.0144 against 0.0156 at 20M with the same success (80 against 79).
The from-scratch ViT and frozen DINOv2 on plain data end at the same loss (0.014 and 0.013) and 3 against 53 under new
lighting, so training loss cannot see the overfitting that matters here (lesson 2 of the training pipeline, again).

**Success against checkpoint: no decline late in training.** All 118 curves with eleven evaluated checkpoints (104
runs, averaged weights, 100 layouts each): the best checkpoint beats the final one by a median of 3 (what picking the
best of eleven noisy points gives), checkpoints 9 to 11 against 6 to 8 a median of +1.3, and of the 84 that reach 30
only two fall by more than 10 late, both the first takeover dataset (contradictory actions near the shoot, above).
The peak is at checkpoint 7 or later in 70 of 84. Passes over the data: 20M samples on the 2000 plain pruning
demonstrations (1.10M windows) are 18 epochs, the 40M run 36, paired data (3.31M windows) 6, `reason_mix_8k` (2.06M) 10.

| Run (averaged weights, checkpoints 1 to 11) | |
|---|---|
| from-scratch ViT, 1 s memory, plain, seed 42 | 8 32 36 56 63 65 73 73 69 76 70 |
| from-scratch ViT, no memory, 40M (36 epochs) | 0 28 46 51 64 78 69 77 76 76 80 |
| frozen DINOv2, plain, seed 42 | 59 77 88 88 91 92 93 89 91 92 92 |
| frozen DINOv2, paired, seed 42 / seed 44 | 41 61 70 64 78 74 87 84 88 87 88 / 45 63 54 62 72 75 73 73 69 71 63 |
| frozen DINOv3, paired, seed 42 | 42 72 72 81 90 85 91 89 91 86 91 |
| v2's sub-goal fast level, expert sub-goals, seed 43 / seed 44 | 10 26 51 60 72 71 85 83 75 77 75 / 18 31 48 62 79 88 79 81 76 80 83 |

(Paired DINOv2 seed 44 is the one curve of the table that ends below its plateau; its trained weights end at 72.
v3's DINOv2 fast levels were evaluated at the final checkpoint only.)

**New layouts.** Confirmed: demonstrations use seeds from 0 (8000 at most), validation layouts from 900,000,
evaluation from 1,000,000 (`eval.py`); every closed-loop result on disk starts at 900,000 or above, except the
rollouts recorded as training data (from 300,000 and 700,000). Closed-loop success on demonstration layouts was never
measured; the one comparison is open loop ("First action chunk, open loop"): the first chunk heads for the named
object in 35% of training layouts and 48% of unseen ones, 12.1 against 11.2 cm from the expert's. No memorised
layouts. Choices made on validation layouts hold on evaluation ones (v3's DINOv2 fast level: `prune` 91 against 90%,
`order` 90 against 94%, `ties` 98 against 95%, `sick` 93 against 86%).

**Instructions: overfit where the words are learned from scratch, fixed by the frozen language model.** The
end-to-end policy on named shoots (three seeds): training phrasings 53, 62, 67 against held-out 28, 36, 41, new words
worst (7 to 11). Per checkpoint, over the three seeds, the gap opens from 3 points at checkpoint 1 (24 against 21%) to
26 at checkpoint 11 (61 against 35%), and held-out success drops at the last checkpoint on all three seeds (41 over
checkpoints 8 to 10, 35 at 11) while training phrasings stay at 61: a word table memorised, the one place where
held-out success turns down while training holds. The stage-1 reasoner, a fine-tuned VLM, likewise: 153 against 78.
v2: 179 against 160 (means of repeats), against 178 and 183 single runs with the task's own program in place of the
written one, so the gap is the writer's (v2's writer test: 100 and 92 as downloaded, 100 and 100 with v3's adapters).
v3's LoRA writer: 700 of 700 training tasks, 382 of 400 held-out frames, 64 of 100 held-out compositions (56 as
downloaded: the adapters raised held-out, not lowered it); in closed loop v3's held-out frames match its training
ones (`ties` 195 against 194, `sick` 175 against 172, `buds` 187 against 189) except `order` (245 against 276: the
held-out pair frame, "before" never seen).

**Visual: overfit to the look, which is the real problem.** From-scratch ViT: 87 plain, 3 lighting, 2 camera, 2
bench. Frozen DINOv2 on plain data: 92, 53, 15, 0. On paired data (three seeds) the looks seen in training hold
(lighting 74 to 81, camera 58 to 71, bench 36 to 46) but the held-out halves of the same situations lose 6 to 9
(lighting), 13 to 18 (camera) and 13 to 19 (bench: 17 to 33); DINOv3 the same (bench 52 seen, 28 held out). The
policy has learned the benches it was shown, not benches. v3 was trained on plain looks only, and its robustness is
unmeasured.

**Data.** More demonstrations of the same look did not help: pruning at 20M, 2000 against 4000 (79, 56, 78 against
65, 76); the cut at 10M, 4000 against 16000 (16000 never switched). The budget did (10M 22 to 34, 20M 78 to 81, 40M
80) and so did diversity: paired looks (lighting 3 to 80) and corrective demonstrations (the cut 8.4 to 6.7 mm). Not
limited by the number of layouts; limited by what the demonstrations show.

**Seeds and shortcuts.** The seed moves results more than any late-training change: paired DINOv2 88, 81, 63; the
sub-goal fast level 42, 75, 83 on expert sub-goals; 611 against 574 of 650 for the two DINOv2 fast levels. The ties
shortcut probe found none (sent to an untied shoot, the fine-tuned level cut the shoot named in 176 of 200 and the
tied one in 2, as before the fine-tune, 180 and 2), and with its sub-goal swapped v2's fast level cut the swapped
shoot in half the episodes: the fast levels follow the sub-goal, not a prior over the scene.

**Answer.** Not in time (no checkpoint curve turns down; train as long as planned and take the final checkpoint), not
over layouts, and not in v3's language. Yes over looks (unseen benches and camera poses), and in any instruction
reader trained from scratch (the end-to-end policy, the fine-tuned VLM). The highest-yield fixes: more distinct
benches and camera poses in the paired re-rendering (the held-out gap is 13 to 19 points even where the trained
looks hold), and the paired looks for v3's fast level and eyes, which have only seen the plain look. A held-out loss
(100 demonstrations from seeds above 1,000,000 as `val_dataset_manifest`) is cheap to add, but closed-loop success
stays the measure.

### The AR4 pick runs: a late drop (in progress)

The two far-camera pick runs that ran to the end (5M samples, 11 checkpoints, 50 test episodes each) peaked and then
fell: DINOv2 DART seed 42 from 32/50 at checkpoint 8 to 20, 19 and 19 at checkpoints 9 to 11; DINOv3 DART seed 44 from
19/50 at checkpoint 9 to 17 and 14. Their training loss did not turn up: it fell from 0.251 to 0.051 by checkpoint 7
and stayed flat after (0.048, 0.047, 0.047, 0.047 per interval; DINOv3 the same to the third decimal). No held-out loss
is logged, so the training loss says only that the fit stopped improving while closed-loop success moved by 13 points.
A 32 against 19 out of 50 is outside 50-episode noise for one pair (Wilson intervals 50-75% and 25-52%), but the
checkpoints were picked by looking at those same test episodes, so the peak is biased upward.

Being measured (2026-11-30, from 12:36 UTC): every checkpoint of both runs on 50 *validation* layouts (seeds from
3,000,000: neither training nor test), the report card (plain, training layouts, lighting, camera and bench seen and
unseen, `bench_random`; 50 episodes each) on the checkpoint the validation layouts pick and on the final averaged
weights; for the five pick-camera runs, the same validation evaluations and 100 test episodes on each run's two best
checkpoints. Results below when in.

**A held-out validation loss from now on.** Every AR4 run gets the flow-matching loss on held-out episodes at every
checkpoint, beside its training loss: 100 clean and 100 DART demonstrations per task family (pick, prune) from seeds
no set uses (900,000 and 950,000), collected with the training set's own code and arm model and drawn in its looks
(about 5% beside each 2000-episode set, by episode: never in training), 20,000 of their windows per checkpoint with the
same noise and timesteps every time (`vla_foundry/validate.py` now seeds them). New runs started from current code
log it in their training log (`train.sh` with `PICKUP_VAL_DATASETS`); runs already training, and every run launched
by `launch_run.sh`, get it from `sim/pickup/val_loss.py` beside the evaluator, in `<run>.val_loss.log`.
Which one a run gets: runs launched from current code on data drawn with code compatible with it validate in the
trainer (`launch_run.sh` with `VALSETS`, when the trainer's copy of `train.sh` has `PICKUP_VAL_DATASETS`); runs
already training, and runs that must use a frozen data-era copy (the pick-camera, prune and prune_one families), get
`val_watch.sh`. Held-out sets: pick (seeds 900,000/950,000, the pick camera), prune (same seeds), prune_one (910,000/
960,000), broad-approach prune (920,000/970,000). Two bugs found on the way: the validation dataloader pairs modalities
with datasets by position, so more held-out sets than training sets broke the mix (fixed in `main.py` and
`val_loss.py`), and the data params are frozen (the fix sets them with `object.__setattr__`).

### Full 3D reach: no turntable, heights, pitched shoots

Why: the policies were said not to move well in height, and the cut's diagnosis agrees (DART8K: height is the worst
axis at the cut). In `prune` the turntable brings each shoot round to the front, so the arm repeats one level reach
from the front at a few heights; nothing in the data asks for another approach. Five situations take the turntable
away and make every axis matter (`sim/pickup/scenarios_reach.py`, tutorial/test-situations.md "Full 3D reach"):
`locked` (R1: no buttons, the plate held, the shoots pointing all round), `heights` (R2: shoots from just above the pot
to just under the flower on plants 19 to 29 cm tall, a cut counting only within 10 mm of the axis in height),
`pitched` (R3: shoots 40 to 60 degrees up or down), `blocked` (R4: a leaf 24 to 27 mm above or below each cut zone)
and `height_named` (R5: "cut the shoot just below the flower", "the one nearest the pot").

**What is the arm's and what is the scenario's.** The next step is another arm, so the work is split: the
scenarios (`scenarios_reach.py`) say what the plant looks like, what is in the way and what counts as success, and ask
the arm one thing, `plan_cut` (a way in to a cut of this shoot, or none). Everything about the robot is in
`sim/pickup/arm.py` (`PandaArm`): the gripper's frame and which way its jaws close, how wide they open, the inverse
kinematics and its joint limits, the arm's collision shapes, the wrist orientations it tries for a cut (in level from
either side, from below or above the shoot, leaning along it), the check of a way in (stepped as the expert's waypoint
follower moves, every pose solved with the expert's own inverse kinematics, 8 mm kept from the plant, 12 from the pot,
25 from the table, the stand and the plate, every joint 0.1 rad inside its limits, and the arm ending in the posture it
starts from), and the settling rule below. Another arm is another class with those methods; the scenarios, the
expert's cut sequence and the evaluation carry over. The existing expert's orientation (level, the jaws upright) is
tried first, so where it is clear a cut looks as in `prune`. Without these scenarios nothing changes: the expert's
actions and states on `prune`, `prune` with `ties` and `prune_turn` with `wind` hash the same before and after (random
starts, two seeds each).

**Every layout can be cut.** A draw is kept only if the arm has a way in to every shoot from its canonical start with 3
mm more clearance than the expert later asks of itself (else the scenario draws again from its own stream; after 40
draws it also draws heights and elevations afresh; after 400 it takes the shoots without a way in off the plant, which
one `pitched` layout in 100 needs). How much of the plant that is (`reach_report.py map`: one shoot turned every 15
degrees round the stem, 5 heights, 7 elevations, 3 plants, 2016 cells): at prune's heights and elevations **70% of the
directions**, by 45-degree sector, seen from the robot, 96% pointing at it, 95% front left, 86% left, 100% back left,
75% straight away, 58% front right, 44% right and 7% back right. Low shoots are the hardest (14% at 3 cm above the
stem's base, 60 to 83% from 7 cm up), steep ones next (43% at 45 to 60
degrees up or down); 53% of all cells.

**The scripted expert** (100 evaluation layouts each, clear starts; `reach_report.py expert`):

| Situation | solved | damaged | steps (median, solved) | cuts from: prune's way / other level / below / above | cut: median (90th pct) | height (z): median, mean, sd | lateral: median, sd |
|---|---|---|---|---|---|---|---|
| `prune` | 99 | 0 | 584 | 100 / 0 / 0 / 0% | 5.8 (9.7) mm | 5.6, -4.8, 1.4 | 0.5, 4.4 |
| `locked` | 100 | 0 | 311 | 29 / 51 / 20 / 0% | 5.2 (6.3) | 5.0, -5.0, 0.8 | 1.4, 1.5 |
| `heights` | 99 | 0 | 311 | 22 / 50 / 29 / 0% | 5.3 (6.4) | 5.1, -5.1, 0.8 | 1.3, 1.4 |
| `pitched` | 95 | 1 | 298 | 0 / 0 / 44 / 56% | 4.2 (6.9) | 3.8, -4.0, 1.8 | 1.7, 1.9 |
| `blocked` | 100 | 0 | 325 | 18 / 39 / 43 / 0% | 5.4 (6.4) | 5.1, -5.1, 0.7 | 1.5, 1.6 |
| `height_named` | 100 | 0 | 94 | 20 / 49 / 30 / 0% | 5.3 (6.3) | 5.1, -5.2, 0.7 | 1.1, 1.4 |

Height (z): the gripper's centre from the shoot's axis across the shoot in its vertical plane, + up; lateral: level
across it. `prune` is the existing expert, which turns the plate.

- **It solves every situation at 95 or more** (95 to 100 without settling, 97 to 100 with it); what it loses is a cut
  that does not close (re-planned until the time runs out) and one `pitched` stem pushed. From random starts the
  existing expert solves 79 of 100 `prune` layouts, 20 of them lost touching the flower on the way from a start among
  or behind the plant, and the new situations lose about as many the same way (89 to 91 of 100,
  measured before the last changes to the planner's margins); demonstrations from random
  starts keep only solved episodes, as before.
- **It uses the new axes**: of its cuts 20 to 43% come from below the shoot (the wrist pitched up), 39 to 51% level at
  another orientation than prune's, and in `pitched` every cut from above (56%) or below (44%).
- **Its own height error is a bias**: it cuts 5.0 to 5.2 mm below the shoot's axis (4.0 in `pitched`; the arm sags
  under its position servos), with a spread of only 0.7 to 0.8 mm (1.8 in `pitched`); laterally 1.1 to 1.7 mm.

**Settling before the cut** (`ScriptedExpert(settle=True)`, `--expert_settle`; the rule is the arm's,
`PandaArm.settle_step`): at the cut, before closing, the set-point is corrected by 0.3 of the hand's remaining error
every control step until the hand is within 1 mm of the shoot's axis along the closing jaws and slower than 5 mm/s, or
2 s pass; the correction is held while the jaws close and let go on the way out. The expert's cut, before and after
(the old numbers in [DART8K]: 5.8 mm median, standard deviations 4.1 / 0.8 / 3.6 mm along the jaws / across / depth):

| | solved | cut: median (90th pct) | height (z): median, sd | along the jaws / across / depth: sd |
|---|---|---|---|---|
| `prune`, as it was | 99 | 5.8 (9.7) mm | 5.6, 1.4 | 4.2 / 0.8 / 3.7 |
| `prune`, settled | 99 | **0.6 (7.1)** | 0.6, 2.9 | 3.0 / 1.2 / 1.7 |
| the five new situations, as they were | 95 to 100 | 4.2 to 5.4 (6.3 to 6.9) | 3.8 to 5.1, 0.7 to 1.8 | 2.3 to 3.7 / 1.0 to 2.1 / 1.9 to 3.8 |
| the five, settled | 97 to 100 | **0.5 to 0.6 (0.6 to 0.7)** | 0.5 to 0.6, 0.1 to 0.2 | 0.2 to 0.4 / 0.1 to 0.3 / 0.2 to 0.4 |

- **Settling takes the expert's cut from 5.8 to 0.6 mm** (median), as successful (99, and 97 to 100), at the cost of
  10 to 20 control steps per cut (0.5 to 1 s). On the new situations the 90th percentile falls to 0.7 mm. On `prune` it
  stays at 7.1 mm: about one cut in seven there is not settled, plausibly because the cut point is planned while the
  plate is still coasting after a turn (not checked).
- **Adopted for the new demonstrations** (every set below is collected with it). The plain demonstrations of the old
  datasets are not re-collected.

**The existing policies on these situations, before any training on them** (final averaged weights; the v3 fast
levels under v3's slow level with the simulator's scene and the task's program from clear starts as e13.sh runs them,
with rule e's resets off on a locked plate, since it assumes a plate that turns; the plain pruning policy from the home
pose with the leaves fixed, as its report card; `prune` 200 layouts, the situations 100, the expert's layouts above):

| Policy | `prune` | `locked` | `heights` | `height_named` |
|---|---|---|---|---|
| v3 fast level `dart8k` seed 42 (adopted) | 178 | 0 (57 of 254 shoots cut) | 0 (29 cut) | 7 (16 wrong shoot) |
| v3 fast level, DINOv2 seed 43 | 183 | 0 (51 cut) | 0 (28 cut) | 0 (11 wrong) |
| plain pruning policy `dp_dinov2_lang_frames_1s_prune2k_leaffix_20m` | 189 | 0 (48 cut) | 0 (27 cut) | 1 (32 wrong) |

Their cuts, across the shoot: median (90th percentile), and in height (z) and laterally: median of the absolute offset
(mean, sd), mm:

| Policy | `prune`: cut / z / lateral | `locked`: cut / z / lateral | `heights` | `height_named` |
|---|---|---|---|---|
| `dart8k` seed 42 | 6.6 (10.9) / 4.6 (-4.6, 2.8) / 3.4 (+0.1, 5.2) | 7.9 (12.1) / 4.6 (-3.7, 5.3) / 3.7 (-1.3, 6.4) | 7.8 (15.8) / 3.6 (+1.1, 8.2) / 5.0 | 10.9 (16.3) / 6.7 (-1.3, 9.3) / 5.8 |
| DINOv2 seed 43 | 8.4 (14.2) / 6.2 (-5.6, 5.8) / 3.4 (+0.2, 5.4) | 10.8 (17.6) / 9.4 (-3.6, 9.8) / 5.8 (+1.0, 6.2) | 13.4 (22.1) / 10.3 (+4.8, 11.1) / 6.5 | 16.7 (23.1) / 15.4 (-2.3, 15.9) / 6.3 |
| plain pruning policy | 7.8 (13.6) / 5.8 (-4.7, 6.1) / 3.1 (-0.2, 4.8) | 10.6 (17.2) / 8.5 (-3.6, 9.4) / 4.9 (+1.5, 6.4) | 9.0 (16.9) / 7.1 (-1.0, 9.9) / 3.4 | 11.6 (19.5) / 6.6 (-4.5, 10.1) / 5.4 |

- **Without the turntable none of them prunes a plant** (0 of 100 on `locked` and `heights` for all three): each cuts
  the shoots that happen to point toward the robot (48 to 57 of 254) and runs out of time on the rest. The plain
  policy, told "cut the shoot just below
  the flower", cuts another shoot in a third of the episodes: it does not read the instruction.
- **Where they do cut, height is the worse axis**, as on `prune` (DART8K), and worse than on `prune`: a spread of 5
  to 10 mm in height on `locked` against 3 to 6 on `prune`, 8 to 16 on the new heights, laterally 5 to 7. Even the
  `dart8k` fast level, which corrects height on prune's frontal approach, spreads 5.3 mm on `locked` and 8.2 on
  `heights`.
- `pitched` and `blocked` were stopped part-way when a GPU of the machine failed (below) and are run again with the
  trained policy.

**Demonstrations for training** (settled expert, random starts, a tail of 10, leaves fixed, unused shoots parked as
built; shards with the frame 1 s back): `locked` 693, `pitched` 492, `blocked` 456, `heights` 273 (each stopped short
of its target and kept: the collections were hit by the failures below; every episode is written only once solved, and
a check of a hundred episodes of each found no blank frames), and 1115 corrective (DART: 0.02 rad, quiet within 3 cm
of a cut, as DART8K) demonstrations of plain `prune` (2385 attempted). The corrective sets of the situations themselves
and `height_named`'s are not collected yet. The run planned on them, `dp_dinov2_lang_frames_1s_reach3d_dart_20m` (frozen
DINOv2 1 s policy, 20M samples, seed 42, the corrective sets 0.6 of each batch from the start, the old 2000 plain
demonstrations and the new situation sets 0.4), has not started: one of the two GPUs used failed (it needs a reset), and
then the machine's NVIDIA driver library was updated under the loaded kernel module, so no new process can use a GPU
until the machine restarts.

What is arm-specific in all of this, for the move to another arm: `sim/pickup/arm.py` entire (the gripper's frame and
opening, the inverse kinematics, joint limits and the posture it keeps, the collision shapes checked, the candidate
wrist orientations, the check of a way in, the settling rule and its gains), and the expert's cut sequence's speeds
and distances (`expert.py`, unchanged from prune). The situations, their success rules, the reach map's method and the
evaluation carry over; the numbers that depend on the arm are the reach map's shares, which layouts a draw keeps, and
the expert's precision.

Runs: the expert on about 3000 episodes (reports and settling), the reach map (2016 cells), 1500 baseline episodes,
five collections (3029 kept), in `results/pickup/reach/`. GPUs 6 and 7 of an L40S machine were held from 07:20 to 11:10 UTC for the evaluations (7.7
GPU-hours held, mostly at low load; the expert and the collections run on the CPU and render on the GPU).


## Moving to the AR4

From 2026-11-29 the simulation trains for an Annin AR4 MK3 with its two-jaw servo gripper, the arm the policy is meant
to run on; the Panda's work is over (its datasets are deleted, the checkpoints this notebook cites are kept). Two
models of the arm are used: a public stand-in transcribed from the MIT-licensed ROS description
(`sim/pickup/assets/third_party/annin_ar4/`, the URDF's joint frame), and the real arm's calibrated model (its
firmware joint frame, so that joint angles are the real arm's numbers). The calibrated model was kept private at
first; since 2026-11-30 it is in the repository and the default (`sim/pickup/assets/ar4_calibrated/`, with the 6 mm-pad
variant and the R2 wrist-camera mount; its README gives the calibration and the licences). Where this notebook says
"the private model" it means this calibrated model. Every number in this section is the calibrated model's unless
marked "stand-in". The code: `sim/pickup/robot.py` (which arm, its joints,
gripper, tool frame and home, from the model: `PICKUP_ARM`, `PICKUP_ARM_XML`), `arm.AR4Arm` (training-pipeline.md,
section 8, lists every change), `sim/pickup/expert_check.py` (the expert measured).

**The test is a grip now, not a cut.** The real gripper cannot cut. A grip of a target (a side shoot, a stem): the
gripper commanded shut, the target between the jaws inside its grip zone (20 to 50 mm out along a shoot from the main
stem's axis), **both** jaw pads touching it, for 3 control steps in a row. Each grip records its error from the
intended point (on the shoot's axis 35 mm out), in mm, in all and by axis (`env.grip_error`; results.json:
`grip_errors`). A shoot gripped is pinched off (its outer part comes free, as a cut's did), so pruning still shows its
progress and the tasks keep their structure; pick-ups stay lift-and-hold. User-facing names follow (`gripped`,
`grip_checks`, `grip_off_band`); the instructions are unchanged. The Panda's coupled fingers rarely touch a rigid
shoot with both pads, so the Panda's `prune` expert fails the new rule (0 of 16): it is kept loadable, no more.

**What the AR4 needed, in the order it showed** (each found from an expert trace, `expert_check.py --debug`):

| Found | Measured | Done |
|---|---|---|
| The servos chatter | the arm held still at a pose: every joint's force flipping between its limits each step, the hand 11 mm low | implicit-in-velocity integration for the AR4 (its servos' damping, kv up to 80 on an armature of 0.01, is unstable explicit at 2 ms): the same pose held to 0.06 degrees |
| Small objects slide out | a 20 mm cube lifted at 16 cm/s crept down the 6 mm pads 1.2 mm a step and fell out; at 8 cm/s it did not move; no-slip iterations, friction 3 and other solver settings changed nothing; explicit and RK4 integration held it but chatter | the AR4's expert lifts at 6 cm/s: `pick_cube` 25 to 61 of 64, `pick_target` 35 to 59 of 64 |
| The jaws pass through a shoot | an unlimited servo shuts the 10 g jaws in a few milliseconds (about 8 m/s at contact): they closed through a 6 mm shoot | the gripper's servo moves its whole stroke in 0.4 s (assumed, not measured on the real gripper) |
| The IK folds the arm over its shoulder | from the real home pose (pointing to the side) the solver reached the front with joint 1 turned backwards, joints 2 and 3 at their limits: 14 of 32 `pick_cube` starts stuck | the IK seeded from the home posture turned on joint 1 toward the target; 6 joints: no posture bias; where the solver ends outside the limits, again from the wrist flipped and from the turned home |
| The forearm's roll drifts | with the wrist nearly straight, joints 4 and 6 turn the tool alike; joint 4 ran into its limit and the wrist flipped | joint 4 costs five times the others in the solver |
| Joint 6 turns less than a full turn | 325 degrees: an orientation and its half turn are not both reachable | every orientation tried both ways round (the jaws are alike) |
| The wrist camera's mount | the real arm's camera hangs on a bracket far out to one side, level with the fingertips: it hit the table pressing a button, the plant on the way to a shoot, and the arm's own first link when the arm folded near its base (the hand 5 cm short of its set-point, no contact with the world) | pressing with the bracket level across the table and leaning 10 degrees; "pointing down" with the bracket across the table; the planner checks every link from the forearm out, the mount included, against the plant and the arm itself (5 mm) |
| The scene is too tight | scaled by 0.7, 0.8 or 0.9 about the base (the plant with it), the expert gripped no shoot in 32 `prune` episodes: at the cut the hand met the stem, the flower, the pot or the other shoots for every orientation it could reach | the scene at full size, moved 10 cm toward the robot (the stand 45 cm out); a facing shoot then had a way in from the canonical start in 12 of 12 layouts; the objects to pick scaled by 0.45 to fit the 28 mm jaws |
| The planner and the expert disagree | the planner stepped its set-points freely, the expert caps joint speed (1.2 rad/s, under the real controller's): the paths parted and the expert stuck or hit the stem | the planner simulates the cap; turns and travel to the lane are joint-space moves (a straight line through the joints, checked), the approach a straight line; `prune_one` 40 to 52 of 64 |
| No way in from the front | for some layouts no orientation reaches the facing shoot clear of its own leaves, the stem and the pot | the plate turned 30 then 60 degrees either way and planned again; any shoot with a way in as the plant stands is gripped first, turned or not |
| A waypoint never reached | the arm held back where its plan said it was clear | a waypoint not reached in 150 steps: planned again from where the arm is |
| The AR4 is slower | the joint-speed cap and the turns | episode limits half as long again (`prune` 1500 steps) |

**The scripted expert on the AR4** (`expert_check.py`, random starts, settling on, layouts from seed 0, the private
model; Wilson 95% intervals):

| Task, situation | Solved | Failures | Grips | Grip error, mm: in all; height across the shoot (median / 90th percentile) |
|---|---|---|---|---|
| `pick_cube` | 192/200 (92-98%) | out of time 8 | | |
| `pick_target` | 185/200 (88-95%) | out of time 15 | | |
| `prune_one` | 192/200 (92-98%) | out of time 4, flower touched 3, main stem pushed 1 | 192 | 2.6 / 6.8; 0.3 / 0.4 |
| `prune` | 87/96 (83-95%) | out of time 6, flower touched 3 | 224 | 3.3 / 6.8; 0.3 / 0.5 |
| `prune`, the faster IK (seeds 2,000+) | 41/48 (73-93%) | out of time 3, main stem pushed 2, flower touched 2 | | |

The error "in all" is mostly along the shoot (the expert draws its grip point 31 to 39 mm out, the intended point is
35): across the shoot, where a grip succeeds or not, it is under half a millimetre. Every joint stayed at or under
1.2 rad/s. The full-3D-reach situations (`locked`, `heights`, `pitched`, `blocked`, `height_named`), `prune_turn`,
`prune_named` and `grasp_stem` at 200 episodes each were started twice and stopped twice to give the collections the
CPUs; they are not measured yet. The data below were collected with this expert (commit `087129c`); a collection
replays bit for bit only with the code that made it (`rerender.py` says so; frozen worktrees per collection).

**Recipe change: every approach the arm can make.** On the user's request the data and the tests must cover the
AR4's full range of grip approaches, not the one wrist pose the planner tries first. (1) Every grip and every close of
the jaws is binned (`env.approach`): by the angle of the tool's axis from straight down (top under 20 degrees,
tilted 20 to 70, side 70 to 110, below over 110), by the wrist's branch (joint 5's sign) and by the jaws' roll about
the tool's axis (45-degree bins); `expert_check.py` and `eval.py` report success and grip error per bin. (2)
`ScriptedExpert(diverse=True)` (`collect.py --diverse_approach`): a grip takes the planner's candidates (level from
either side, from above or below, leaning along the shoot, the wrist either way round) in a random order and makes the
first with a way in; a pick draws the hand's tilt (up to 50 degrees about the jaws' closing axis), its yaw among the
object's symmetric grasps and the wrist's branch, and takes the first it can reach clear of the table and the other
objects, checked as it will move. (3) Two pick situations force it (`scenarios_pick.py`): `raised` (P1: the target on
a pedestal 4 to 12 cm high) and `blocked_top` (P2: a plate 3.5 to 6 cm above the target). (4) The next collections
(`prune`, the reach situations, the picks when they are regenerated) use it; the pick runs below are the narrow-approach
baseline. First measurement, `pick_target` diverse, 48 layouts: 41 solved (73-93%); the last close before the lift was
top-down in 39 and tilted in 2, the wrist on one branch in 40, the roll spread over 0, 45, 90 and 135 degrees (3, 25,
12, 1). Most tilted draws are refused: tilted toward the wrist camera's side, its bracket meets the table; the arm's
reach for a broad pick on the table is narrower than the planner's candidates suggest.


**The first pick runs, diagnosed.** At 2.5M of 5M samples the pick_target runs solved 0 to 3 of 50, the best
(DINOv3, seed 44) 12 of 50 (random starts, final checkpoint so far, averaged weights); the failures run out of time.
The best checkpoint's closes: the jaws shut in every episode, on the named object in 90%, but a median 45 mm from it
(within 10 mm in 8%), retrying in 86%; where it closes follows the object across the table (slope 0.89, R2 0.81) and
hardly in depth (0.35, 0.39). Videos of 8 episodes: the hand goes to the right object and closes beside it. Checked and
not the cause: the gripper's direction (1 = open in the data and as served), the start (random starts in front, drawn
as the data's), the pad model (the evaluators load the 6 mm model the data was made with), the control rate and chunk
(20 Hz, 8 of 15). Found: (1) **the front camera**: the plant's camera, 1 m from the objects' area, draws the 20 mm
objects 4 to 6 pixels wide at 224, and the wrist camera, on its bracket out to the side, mostly sees the table beside
the jaws; the AR4's jaws need about 4 mm laterally where the Panda's needed about 17. The pick tasks get a camera nearer
the objects' area (`rig.PICK_CAMERA_*`; measured afterwards: objects about 1.45 times as wide, not twice, below). (2) **Normalisation**: joint 4 barely moves in
the pick data (std 0.002 rad, its rare excursions 45 standard deviations out); the scale is floored at 0.05
(`--data.normalization.epsilon 0.05`) in the runs from here on. Seven of the nine runs were stopped and start again on
the pick data drawn again with the new camera (`*_pc`: each demonstration drawn three times, once plain and twice in
the training looks, no old-camera frames); DINOv3 seed 44 and DINOv2 seed 42 finish as the far-camera baseline.

**Unmeasured assumptions** (guesses that make testing easier, all in `sim/pickup/rig.py` so that measured values
replace them in one edit): the work area in front of the base where joint 1 near zero points the arm, the plant's stand
45 cm out (`WORKSPACE_SHIFT`); the front camera's pose, the Panda's moved with the work area (`FRONT_CAMERA_*`); the
gripper's stroke, open to shut in 0.4 s (`GRIPPER_CLOSE_S`); and deployment's start: the real arm begins at its home
pose (pointing to the side), a scripted move takes it to the ready pose in front (the home posture turned on joint 1),
and the policy is handed the arm there (`READY`, `eval.py --ready_start`), while the data and the evaluations start from
random poses in front. The wrist camera's mount stays as the real arm has it: tilted grasps stay rare where it hits.

**Sim change: jaw pads over the full jaw face.** The real arm's calibrated model drew each jaw's pad over the
fingertip's last 6 mm only; the public jaw meshes have faces about 21 mm deep (18 mm behind the grip point to 3 mm
beyond). On the user's word ("whatever makes testing easier") the private model's pads now cover the full face (the
private model and its export script only); collections made before keep the 6 mm model (they replay only with the
model file they were made with: `rerender.py` checks its hash). The expert re-measured on the long pads: below.

The expert on the long pads (the code of `7a31320`, 200 layouts each, seeds from 0): `pick_cube` 192/200 (92-98%,
as on the 6 mm pads), `pick_target` 190/200 (91-97%, 185 on 6 mm). With every approach (`--diverse`): `pick_cube`
171/200 (80-90%; its last close top-down in 182 episodes, tilted in 1; the wrist's second branch in 11), `pick_target`
172/200 (80-90%; top-down 164, tilted 19, of which 17 solved; second branch 14), `prune` 169/200 (79-89%: the flower
touched in 15, out of time 12, the main stem pushed 4; 453 grips, 412 level from the side, 41 tilted, 390 on the
wrist's second branch; height across the shoot 0.3 mm median for both bins). Broad approaches cost the expert about 10
points: they are the motions the arm finds hardest, which is what the user wants practised. In the broad `prune` runs
the commanded joints jumped by up to 2.3 rad in one step where the expert planned again from an arm held back (its
set-point reset to where the arm was): a jump in the commands to fix before that data is trained on.

**A replay bug, fixed.** The expert keyed its per-waypoint state (the jaws' half turn, joint-space moves, the stuck
count) by `id()` of the plan's list; Python reuses ids, so the expert's choices depended on memory addresses and a
`prune_one` collection did not replay (seed 27). The keys hold the plan itself now (`_WaypointKey`), and
`rerender.py --from_actions` replays a collection made with `--park_reset` from its recorded commands (and its DART
noise drawn again from the seed) without running the expert again; the AR4 pruning data was re-rendered that way.

**The pipeline on the AR4** (2026-11-29/30, machine B, all ten GPUs). `pick_target`: 2000 clean demonstrations
(seeds from 0, 2200 attempted, 174,315 frames, 156 s with 64 processes) and 2000 DART ones (0.02 rad, seeds from
400,000, 3252 attempted, 189,706 frames, 347 s), each re-rendered in paired looks (lighting, camera, bench,
`bench_random`: 2 copies plus the source, 6000 episodes, 7 and 9 minutes) and in lighting only (for the run without the
camera and bench moves), 1 s shards of 17 to 23 GB each (4 to 6 minutes). `prune_one` and `prune`: 2000 clean and 2000
DART demonstrations each, collected (80 processes for `prune`, about 30 demonstrations a minute each), then
re-rendered (lighting, camera, bench, distractors, `bench_random`; and lighting with distractors only).

The smoke run (`dp_dinov2_lang_frames_1s_ar4_pick_target_smoke_1m`: frozen DINOv2, the paired clean demonstrations,
1M samples, 320 samples/s while the machine was loaded): training and serving agree (open-loop on training windows,
the first action off by 4 to 11 mrad per joint, against 15 to 103 for repeating the last action); closed loop at 0.33M
samples 0 of 50. **Episodes must start as the demonstrations do**: from the home pose, which points the arm to the side
(joint 1 at -95 degrees), the policy closed 339 mm from the object in every episode; every evaluation of the AR4 now
starts from a random pose in front (`--random_start`), as the demonstrations do. On the real arm the policy should be
handed the arm at such a pose, not at home (or the data must include starts from home).

## Training on frames that look real

In progress (from 2026-11-29, machine B). The question: keep MuJoCo's physics and the recorded actions, and repaint
every frame as a photograph with an image or video generator conditioned on the simulator's own geometry; does a policy
trained on those frames hold better on looks it never saw (today 13 to 19 points below the trained looks) and, later,
on the real arm? Phase A asks whether a repaint keeps the geometry a policy needs (the gripper and the target where the
simulator has them, to a few pixels); phase B trains on repaints against the procedural looks, three seeds each.

**Inputs** (`sim/pickup/photo_inputs.py`). From `ar4_pick_target_2k_rs_tail10` (the 6 mm pads model, the pick
camera): 216 frames, 4 per episode at 15, 45, 70 and 90% of its length, from 54 episodes spread over the 2000; and 4
clips of 24 consecutive frames around the jaws closing (flicker). Each is replayed from its recorded commands and drawn
in the plain look by both cameras at 224, 448 and 1024 pixels, with its depth and a segmentation (background, table,
arm, hand: the last link with the gripper's housing and the camera's bracket, gripper: its base and jaws, target, other
objects). Drawn again, the frames match the pick-camera set's plain copies to 0.7 to 1.1 grey levels per pixel (its
JPEG). Found on the way: the code at the repository's head does not replay seed 129 (it leaves the recorded states at
frame 32); the code the pick-camera sets were drawn with (commit `ec5b7fb` with its uncommitted pick camera and
`--from_actions`) replays all 58 episodes. A collection replays only with the code that drew it, as the AR4 section
says; that code is not in the repository's history.

**The geometry check** (`sim/pickup/photo_check.py`). SAM 2.1 (hiera-large) is prompted with each part's box from
the simulator, widened by 15% of its size, and the point deepest inside the part, once on the repaint and once on the
simulator's own render; the measure is the IoU between the two masks, the shift of their centroids and the error of
the tool-to-target vector, in pixels at 224. Compared with the simulator's masks instead, a box alone made SAM take
most of the hand for the jaws (IoU 0.11 on the render itself), so the check asks only whether SAM finds the same part
in the same place in both images. Checked on 16 frames (8 front, 8 wrist), as rendered and shifted 4 pixels at 224:

| | accepted | tool IoU 448 | target IoU 448 | tool shift, px | target shift, px | tool-to-target error, px |
|---|---|---|---|---|---|---|
| as rendered, front | 8/8 | 1.00 | 1.00 | 0.0 | 0.0 | 0.0 |
| as rendered, wrist | 8/8 | 1.00 | 1.00 | 0.0 | 0.0 | 0.0 |
| shifted 4 px, front | 0/8 | 0.59 | 0.32 | 5.6 | 2.9 | 3.6 |
| shifted 4 px, wrist | 1/8 | 0.78 | 0.84 | 3.3 | 3.9 | 7.0 |

(medians; accepted: tool IoU 0.85 or more, target 0.75 or more, every shift and the vector's error 2 pixels or less).
SAM's own masks on the render against the simulator's: gripper 0.82 (front), target 0.57 (front, about 10 pixels
wide at 224) and 0.99 (wrist), tool 0.47 to 0.52. The check also records DINOv2 patch cosine on the target's and the
tool's patches, a CLIP photo-against-render score, and flicker on the clips.

**Generators and licences.** Qwen-Image-Edit-2511 (Apache-2.0); FLUX.2-klein-9B (**FLUX Non-Commercial License**:
research only; this project is open-source, non-commercial research, so since 2026-12-01 it may make training data too, and it made the cross-generator evaluation set); SAM 2.1 (Apache-2.0); CLIP ViT-B/32 (MIT);
Cosmos3-Nano-Sim-Transfer (OpenMDW-1.1, commercial use allowed). Cosmos3-Nano-Sim-Transfer does not run in diffusers
(its pipeline exists only in vLLM-Omni and SGLang servers, which need Docker here): it needs NVIDIA's cosmos-framework
(installed in its own environment, not yet run). For the generated-room track: FlashWorld is CC BY-NC-SA (allowed here since 2026-12-01: non-commercial research;
never used), and every HunyuanWorld licence forbids using its outputs to improve another model, so its scenes cannot
train a policy (excluded). Rooms
track, Apache-2.0: Wan2.2-Fun-5B-Control-Camera, MapAnything (its Apache variant), gsplat. On trial for faster rooms:
SANA-Video 2.0 5B (Apache-2.0), whose VAE is LTX 2.3's (**LTX-2 community licence**, its own terms on commercial
use: to be read before rooms made with it train anything shipped) and whose text encoder is Gemma 2 2B (Gemma terms).

**The check, made to measure the geometry and not SAM** (the numbers above are its first version). Three changes,
each from a failure seen on the first repaints: (1) of SAM's three proposals per prompt, the one nearest the
simulator's mask is taken, on the render and on the repaint alike (with one proposal SAM took the whole arm for the
hand on photographs and the hand alone on renders of the same pose: 6 to 12 px "shifts" of a part that had not moved);
(2) the tool (the last link with the gripper) is located by its outline, not by SAM: the shift that best lines up the
repaint's gradient magnitude with the render's inside the tool's widened mask, by normalised correlation
(`edge_shift`); (3) **lookalikes**: blobs on the bench, 0.3 to 4 times the target's area, within 12 CIELAB units of the
target's colour in the repaint, that the simulator does not have (a second hex nut; red screwdriver handles beside a
red cube). Accepted: the tool's outline and the target each within 1.5 px at 224, the target's IoU 0.75 or more, no
lookalike. On 12 frames, both cameras, as rendered and shifted:

| | accepted | tool outline shift, px | target shift, px |
|---|---|---|---|
| as rendered | 24/24 | 0.0 | 0.0 |
| shifted 2 px | 0/24 | 2.0 | 1.9 |
| shifted 4 px | 0/24 | 4.0 | 2.5 (front), 3.9 (wrist) |

**First repaints: what failed** (2 frames each, both cameras, on a GPU shared with a training run; seconds per image
on that shared GPU):

- **From noise, the render as the edit's input**, any prompt: a realistic photograph of *another* scene (a different
  arm, the objects elsewhere). Qwen-Image-Edit-2511 at 1024 px and 30 steps, 246 to 279 s per image with CPU
  offload; FLUX.2-klein at 1024 px and 4 steps, 74 to 90 s with offload. A long scene description made it worse; a
  short edit instruction did not fix it.
- **SDEdit** (the denoising started from the render's latents noised to a level): both models' schedules are shifted
  towards high noise (FLUX.2-klein's 8 steps at 1024 px: 1.00, 0.99, 0.97, 0.94, 0.91, 0.85, 0.76, 0.58), so a start at
  0.7 or 0.92 left one to three steps and **returned the render almost unchanged** (48 s per image with offload).
  Qwen at 512 px first drew stripes: it encodes its reference at 1024 x 1024 whatever the output size, and the first
  tokens were taken as the output's grid (fixed: the reference resampled to the output's grid).
- **CPU offload** cost about 35 s per image on the loaded machine; the weights are now stored in float8 (the
  transformer and the text encoder) and stay on the GPU: FLUX.2-klein 21.3 GB at peak, 20 to 24 s per image at 8 steps.
  Qwen in float8 without offload took 30.4 GB and ran out of memory beside the training run; it keeps the offload.

**What works: the region lock** (`photo_repaint.py --lock`). The denoising starts from noise, but after every step the
latent tokens under the arm, the gripper and the objects (any pixel of them in the token's 16 x 16) are reset to the
render's own latents noised to the present level, with the noise the run started from, until the level falls to
`--lock`; then the whole image is denoised together, so the locked parts take the photograph's materials and light
while their outline stays the simulator's. The bench and the room are generated freely. On the wrist camera, the words
"the robot arm" made FLUX.2-klein draw a whole arm in the background; the wrist prompt names only the jaws now.

**Sweep, version 1** (FLUX.2-klein-9B, 16 steps, bank A; the frames every 18th of the 216 and every 9th for the first;
both cameras; medians; CLIP photo probability of the simulator's own frames: 0.03 front, 0.01 wrist):

| Setting | images | accepted (front / wrist) | tool outline shift, px (p90) | target IoU / shift, px, front | lookalikes, front | CLIP photo probability (front / wrist) | s per image |
|---|---|---|---|---|---|---|---|
| lock 0.9 | 40 | 30% / 85% | 0.0 (0.0) | 0.70 / 0.59 | 25% | 0.99 / 1.00 | 55 |
| lock 0.9, the bench's outline to 0.97 | 24 | 83% / 92% | 0.0 (0.0) | 0.94 / 0.10 | 17% | 0.12 / 0.51 | 43 |
| Qwen-Image-Edit-2511 at 512 px, 20 steps, lock 0.9 (CPU offload) | 16 | 0% / 12% | 4.1 (4.9) front, 3.3 (4.1) wrist | 0.36 / 2.1 | 12% | 0.89 / 0.78 | 111 |

Qwen at 512 px does not hold the geometry: the tool's outline moves 3 to 5 px and in some frames the arm's pose
changes. At 512 px a latent token covers 32 x 32 pixels of the 1024 render, the lock holds a coarser outline, and the
reference Qwen encodes at 1024 is resampled onto that grid; Qwen at 1024 px (about 6 minutes an image on the shared
GPU) is the next test. Of the two generators only FLUX.2-klein held the arm to the pixel, and its licence keeps it
out of training data.

The tool never moved (0.0 px in every image of both settings): the lock holds the arm and the gripper exactly. The
target moves little; the front camera's failures are the target's IoU (an object about 10 pixels wide at 224 whose
edges the repaint softens) and lookalikes. Holding the bench's outline to 0.97 doubles the acceptance and costs most of
the realism: the bench keeps the simulator's flat brown (its colour is in the latents' low frequencies, held through
the first steps). Two failures the check does not count, seen in the gallery: with the bench free, the wrist camera's
bench sometimes becomes a wall (a pegboard where the simulator has the bench, 1 of 8 frames in the gallery), and the
front camera sometimes draws the arm's links that are out of the render's view across the bench (2 of 8). A depth
check of the repaint (a metric depth model on the photograph against the simulator's depth) would count the first; the
front prompt now says there is one arm.

Gallery and film of version 1 for the user (not in the repo: FLUX.2-klein is non-commercial and kept for evaluation):
`vla-ar4-04-repaint-v1-klein-region-lock.mp4` and `.png` (sim front and wrist, then the repaint, labelled with the
check's verdict).

**Generated rooms** (`photo_rooms.py`, `photo_orbit.py`, `photo_splat.py`, `scripts/photo_rooms.sh`; Apache-2.0
models only, so that the rooms can be training data). A room is made once and is 3D, so both cameras see one
consistent room at any pose, and drawing a frame into it costs milliseconds instead of a generator's minute:

1. **Seed**: the bench with the arm and the objects hidden, drawn by the front camera at 1024 px, repainted by
   Qwen-Image-Edit-2511 with the bench's outline held (`--lock_table`) and a prompt from bank A (training rooms) or
   B (held-out rooms).
2. **Videos**: Wan2.2-Fun-5B-Control-Camera (VideoX-Fun, float8, CPU offload) from the seed along three camera paths
   written from the front camera's pose (`photo_rooms.paths`: orbits of 35 degrees left and right about the vertical
   through the camera's aim point, and a push-in over 55% of the distance pitching 25 degrees down, toward the wrist
   camera's distances), 49 frames at 704 x 704, 30 steps.
3. **Splat**: MapAnything (Apache variant) on the seed and every 4th frame of the three videos (37 views; metric depth,
   poses, the seed's camera as the world), 600,000 of its points as the first Gaussians, then 3000 steps of photometric
   L1 (gsplat 1.5.3, built for the L40S).
4. **Registration**: the seed's camera is the front camera; the scale is the median ratio of the simulator's depth to
   MapAnything's on the bench's pixels of the seed.
5. **Composite**: per frame, the splat drawn from the camera's pose (front: fixed; wrist: the hand's pose at that
   frame, from photo_inputs.py's `cam_T`); on the simulator's bench top, a texture rectified out of the seed (0.5 mm
   texels on the bench plane, sampled per pixel through the simulator's depth), sharp where the splat is a blur; the
   simulator's arm, gripper and objects over it; their shadows carried as the ratio of the simulator's bench with and
   without them (photo_inputs.py draws both).

**Version log of the generated rooms:**

| Version | What changed | Measured | Seen |
|---|---|---|---|
| v0, room00 | the pipeline end to end | seed 361 s (Qwen, 1024 px, 20 steps, CPU offload, shared GPU); videos 448, 391, 673 s; splat 180 s (37 views, L1 0.04 after 3000 steps); scale 0.544 from 230,940 bench pixels; composites 308 ms a frame | the objects were missing from every front composite (a depth test against the splat: its bench a few millimetres above the simulator's hid them); the wrist camera's view a blur of large Gaussians centimetres from the lens |
| v1, room00 | the bench top from the rectified seed texture; the foreground always drawn (no depth test) | composites 437 to 447 ms a frame (624: 216 frames and 96 clip frames, both cameras) | front: the objects on a real cutting mat with the arm's shadow; wrist: the mat sharp under the jaws, the area beyond the bench a blurred splat; the seed's red screwdrivers lie beside the objects (lookalikes of the red cube); Qwen drew a bench smaller than the simulator's, so shelves stand where the simulator's bench extends, near the arm's base |

| v2, room00 | the bench's outline held (the table's tokens within 3 of its outline to 0.97, its surface free); the seed prompt names no tools and asks for a bare bench that fills the view; the push-in path to 70% of the distance, 30 degrees down; 6000 splat steps | seed 352 s; videos 590 s (push-in) and about 10 min each (the machine at a load of 100 to 300); splat 135 s (L1 0.02 to 0.03 late in the fit); scale 0.441 from 229,608 bench pixels; composites 0.52 s a frame | front: the generated bench now covers the simulator's (a large cutting mat, nothing on it near the objects); wrist: the mat sharp under the jaws, but where the wrist camera looks past the bench's edge (the simulator's floor) the splat is still a blur, a region no camera path saw |

Films for the user: `vla-ar4-06-env-v1-room00.mp4`, `vla-ar4-07-env-v2-room00.mp4` and their `.png` contact sheets
(fly-through of the splat along the three paths, recorded frames sim | composite, front and wrist, and for v2 four
clips of consecutive frames).

**Cosmos3-Nano-Sim-Transfer** (NVIDIA's cosmos-framework, eager, 4 steps, full history, guardrails off; a GPU of its
own: its layer streaming refuses the causal model). The 4 clips of photo_inputs.py, both cameras, as 21-frame videos
at 640 x 640 and 20 fps, one control per video, prompt bank A in words. 65 to 101 s per video with the model loaded
each time (about 35 s of it the load: the command takes several requests at once), 36 GB at peak. 84 frames per
control and camera:

| Control | accepted (front / wrist) | tool outline shift, px (p90) | target IoU / shift, px, front | CLIP photo probability (front / wrist) | flicker on still pixels, grey levels (front / wrist) |
|---|---|---|---|---|---|
| depth | 11% / 42% | 0.0 (0.0) | 0.66 / 1.0 | 0.68 / 0.35 | 0.7 to 0.8 / 2.1 to 4.5 |
| edge | 29% / 77% | 0.0 (0.0) | 0.69 / 0.5 | 0.86 / 0.64 | 0.8 to 1.5 / 3.0 to 4.8 |
| segmentation | 24% / 39% | 0.0 (0.5) | 0.58 / 0.9 | 0.94 / 0.67 | 0.7 to 0.8 / 2.2 to 6.0 |
| blur | 20% / 85% | 0.0 (0.35) | 0.61 / 0.8 | 0.04 / 0.00 | 0.4 to 0.5 / 0.7 to 0.8 |

The video model holds the arm as well as the region lock does and flickers less than a grey level on the front
camera's still pixels, at about 1.7 s a frame (30 times cheaper than an image repaint here). But **the depth, edge and
segmentation controls carry no colour, and it repaints the objects in colours of its own** (the green can black or
white, the red cube cyan or green, in the gallery): a policy told "pick up the green can" would be trained on a black
one. The blur control keeps the colours and keeps the simulator's look with them (CLIP photo probability 0.04). The
check measured the target's place, not its colour; it now also measures the target's colour shift (CIELAB distance of
its median colour, `target_colour_de`). Film: `vla-ar4-08-cosmos3-sim-transfer-controls.mp4`. Candidate fixes, not yet tried: recolouring
the objects' pixels to the simulator's colours under the video's shading; feeding instance and canonical-coordinate maps
so an object keeps its look (MemoRenderer, arXiv 2611.37359; "A Mesh to Remember", arXiv 2611.32445: neither has
released code); SANA-Video 2.5's reference images bound to subjects (arXiv 2611.37711: weights not released).

**Training sets in the rooms** (`photo_room_data.py`): the pick sets replayed from their recorded commands (states
checked every frame) and every copy drawn in a room, rerender.py's layout. The replay must run with the numerical
libraries the data was drawn with: in the 3D environment (numpy 2.5.5, scipy 1.18.1) the random start's inverse
kinematics came out a float step apart and seed 0 left its recording at frame 52; pinned to the drawing environment's
numpy 2.4.4 and scipy 1.17.1 it replays. Cost, one process: 0.12 s per frame and copy (both cameras, 224 px) once the
splat is kept on the GPU (moving it there for every image had cost more than the rest).

**Phase A, as it stands.** A repaint can keep the simulator's geometry to the pixel (FLUX.2-klein with the region
lock: the tool 0.0 px in all 64 images, the target 0.1 to 0.6 px, 57% of images accepted, 88% with the bench's
outline held as well, at a large cost in realism), but no generator measured here does it at a cost a training set
can bear: 43 to 111 s an image on a GPU shared with a training run (40 GB of an L40S free), so the clean pick set alone
(174,315 frames, both cameras: 349,000 images) would take 4,000 to 11,000 GPU-hours. The repaints serve as the cross-generator held-out
test (FLUX.2-klein, bank B rooms), not as training data. Training data come from the generated rooms (a room is made
once in about 40 minutes and a frame drawn into it in under half a second, live in closed loop through the `room`
scenario). Not measured yet: Qwen at 1024 px; Cosmos3-Nano-Sim-Transfer (needs a GPU of its own); flicker (the clips
are drawn, not yet repainted).

**Status (2026-11-30, 06:20 PST).** The repaint sweep was stopped after the settings above (the controls from noise
were not run: every generator composed a new scene from noise in the first tests). Phase B, under way on a GPU of
its own: the 8 rooms of env v2 (00 to 03 training, bank A; 04 to 07 held out, bank B); the pick sets (clean and
DART) drawn in the training rooms, 3 copies per episode as the pick-camera sets hold; the rooms arm and the 25% mix
arm, DINOv3, seed 42 first, against the procedural arm's seed 42 (the port's run of the same recipe), then the cards
(plain, the held-out looks, the held-out rooms live through the `room` scenario) and the open-loop test on FLUX.2-klein
repaints (bank B, region lock) of 40 held-out (t - 20, t) pairs from 60 new evaluation episodes (seeds from
1,000,000). Seeds 43 and 44 of every arm wait for GPUs. At 40 to 110 s per image on one shared GPU, repainting a
training set frame by frame (the clean pick set: 349,000 images of both cameras) would take thousands of GPU-hours:
the training data of phase B come from the generated rooms, with the frame-by-frame repaints as the realism reference
and the held-out test.

**Wan2.2-Fun against SANA-Video 2.0 for the rooms** (room00's Qwen seed; GPU shared with the two phase B trainers).
SANA-Video 2.0 5B has no camera control: its image-conditioned mode (the 50-step base; the 4-step student takes text
only) was asked for each path in words ("the camera slowly orbits to the left around the workbench"). 33 frames at
704 px: 49 frames ran out of memory at the LTX-2.3 VAE's decode beside the trainers, and the VAE's causal and
chunked variants do not load LTX-2.3's weights. Each set of videos reconstructed as the rooms are (MapAnything,
gsplat, held-out frames between the fitted ones):

| Videos | s per video | held-out PSNR, dB | camera spread, m / turn, degrees | wrist pixels covered |
|---|---|---|---|---|
| Wan2.2-Fun, poses, 49 frames, 30 steps | 590 to 951 | 24.7 | 0.164 / 30.8 | 94% |
| SANA 2.0, prompted, 33 frames, 20 steps | 162 to 252 | 27.1 | 0.035 / 1.3 | 87% |
| SANA 2.0, prompted, 33 frames, 50 steps | 156 to 465 | 26.5 | 0.031 / 1.1 | 84% |

SANA is 3 to 4 times faster per video, but asked in words it barely moves the camera (1 degree against Wan's 31), so
its sharper videos hold almost no parallax and its rooms cover less in 3D; its higher held-out PSNR is that of a nearly
still camera. The rooms keep Wan's pose-controlled paths; SANA-Video 2.5's camera and reference control, if its weights
are released, is the next thing to try. Film: `vla-ar4-09-rooms-wan-vs-sana.mp4`.

**Phase B, the design.** Three arms, the same trajectories and frame counts (each set holds 3 copies of every clean
and every DART demonstration), DINOv3 frozen, DART 0.6 of the samples, 5M samples, the normalisation's scale floored
at 0.05, the procedural sets' statistics for all: **procedural** (the pick-camera sets: a plain copy and two of
lighting, camera, bench, `bench_random`), **rooms** (three copies, each in one of the four training rooms; no plain
copy), **mix** (the procedural sets with the rooms sets as 25% of the samples). Seed 42 of the procedural arm is the
port's run of the same recipe; seeds 43 and 44 of every arm as GPUs come. Every arm is trained and scored with the code
the pick-camera sets were drawn with (`8607a76`; the wrist camera's near clip changed after it). A result from the
three literature tests changes how this must be read: depth-lifted image tokens with 4D rotary positions (test 2)
scored about 89 to 91 of 100 plain and about 90 on held-out cameras and benches, against 74 plain and 44 on held-out
cameras for the standard recipe (seeds not yet matched). If that holds, geometry alone closes most of the look gap on
the simulator's own looks; the photoreal arms are then to be judged as complementary to it (the rooms with 4D
positions is the next experiment), and on what the simulator's looks cannot test: photographs.

**The trainers' health** (12:03 PST): rooms and mix at 196 samples/s each, side by side on one L40S, checkpoint 3 of
10, loss 0.049 and 0.058, no errors; procedural seed 43 on a slot of its own at 129 samples/s, checkpoint 2. Its first
start failed three times in a minute (the shared environment imported the training code from another checkout, whose
configuration classes refused the run's; PYTHONPATH now points at the training checkout), hence three short log
fragments, deleted.

**The held-out photoreal test, first numbers.** The FLUX.2-klein repaints of the 40 held-out pairs (both cameras, both
frames; bank B rooms, region lock 0.9; 41 s an image): 49% of the front images accepted and 90% of the wrist's, the
tool 0.0 px, the target 0.4 px (front), CLIP photo probability 0.98; the target's colour moved 25 CIELAB units
(median, front) and 11 (wrist). Open-loop action error over the 15-step chunk, the arm's joints, radians (mean of 40
pairs, standard error), the same pairs and sampler noise for every set; the held-out rooms are the same pairs
composited into each of rooms 04 to 07 (mean of the four):

| Policy | sim | FLUX repaints | held-out rooms | gripper: sim / FLUX / rooms |
|---|---|---|---|---|
| procedural DINOv2, seed 42, final (41/50 closed loop) | 0.0058 ± 0.0007 | 0.0317 ± 0.0051 | 0.0121 | 0.020 / 0.172 / 0.055 |
| procedural DINOv3, seed 42, final | 0.0053 ± 0.0006 | 0.0215 ± 0.0022 | 0.0130 | 0.021 / 0.083 / 0.054 |
| procedural DINOv3, seed 42, checkpoint 3 | 0.0092 ± 0.0009 | 0.0225 ± 0.0025 | 0.0141 | 0.046 / 0.072 / 0.065 |
| rooms DINOv3, seed 42, checkpoint 3 | 0.0136 ± 0.0013 | 0.0194 ± 0.0022 | 0.0106 | 0.054 / 0.131 / 0.050 |
| mix DINOv3, seed 42, checkpoint 3 | 0.0099 ± 0.0010 | 0.0149 ± 0.0015 | 0.0110 | 0.044 / 0.064 / 0.050 |
| **rooms DINOv3, seed 42, final** | 0.0119 ± 0.0013 | 0.0158 ± 0.0014 | **0.0078** | 0.048 / 0.093 / 0.039 |
| **mix DINOv3, seed 42, final** | 0.0061 ± 0.0006 | **0.0145 ± 0.0014** | 0.0088 | 0.028 / 0.062 / 0.038 |

The procedural policies' error on photographs is 4 to 5 times their error on the simulator's frames, and DINOv3's
smaller than DINOv2's (0.0215 against 0.0317) though DINOv2 scores higher in closed loop. At checkpoint 3 of 10 (one
seed, matched progress), the mix arm's error on the FLUX repaints is 34% below the procedural arm's (0.0149 against
0.0225; a generator its training never saw), and on the held-out rooms 22% below, at no cost on the simulator's frames
(0.0099 against 0.0092); the rooms arm, with no plain copy, is better on the rooms and worse on the simulator's
frames. Only 9 of the 40 pairs have all four FLUX images accepted (the front camera's 49% compounds), so these are on
all 40; on the 9, the final procedural DINOv3 scores 0.0167 on the repaints and 0.0044 on the simulator. Single seed,
early checkpoints: the closed-loop cards and the final checkpoints decide. **At the final checkpoints** (seed 42,
the same 40 pairs) the mix arm's error on the FLUX repaints is 33% below the procedural arm's (0.0145 against 0.0215)
and on the held-out rooms 32% below (0.0088 against 0.0130), at 15% more on the simulator's frames (0.0061 against
0.0053, within two standard errors); the rooms arm is 27% and 40% below on those, and twice the procedural arm's error
on the simulator's frames (0.0119), which it never trained on plain.

**Phase B, seed 42, closed loop** (final checkpoint, averaged weights; `pick_target`, 50 episodes per cell, layouts from
1,000,000, random starts; the held-out rooms are rooms 04 to 07, bank B, drawn live by the `room` scenario, one per
episode; every arm evaluated by the same code, so the procedural run's 33 here against the port's 30 is the
evaluator's noise):

| Arm | plain | lighting/test | camera/test | bench/test | held-out rooms |
|---|---|---|---|---|---|
| procedural (the port's run) | 33 (52-78%) | 23 | 20 | 23 | 10 (11-33%) |
| rooms only | 2 | 0 | 2 | 1 | 2 |
| **mix (rooms as 25% of the samples)** | 36 (58-83%) | 23 | 22 | 24 | **23 (33-60%)** |

The mix arm matches the procedural arm on every look of the simulator's and solves 13 more of 50 in generated rooms it
never saw (the intervals do not overlap); in those rooms the procedural arm closes a median 31.6 mm from the object,
the mix arm 15.0 mm. With the open-loop result on FLUX repaints (33% lower error), it is the first evidence here that
real-looking rooms in the data carry over to real-looking scenes, at no cost on the simulator's own. **The rooms-only
arm fails everywhere** (2 of 50 in held-out rooms too): it closes 41 to 85 mm from the object (median) and on the wrong
object in 6 to 12% of episodes, though its open-loop error on held-out pairs was moderate (0.0078 on held-out rooms):
without the simulator's clean frames the policy does not learn to place the jaws to the few millimetres the pick needs.
In its own training rooms (room/train, rooms 00 to 03, 30 episodes) it fails too: **1 of 30** (the jaws close on the named object's nearest in 30%, median miss 147 mm), where the mix arm solves **21 of 30** (70%, against 46% in held-out rooms). So the rooms-only arm is limited by training on rooms alone, not by the rooms being new. One seed: seeds 43 of
rooms and mix and 43 of procedural are training. Film: `vla-ar4-13-generated-rooms-phase-b-seed42.mp4` (the card,
then three held-out-room layouts side by side, procedural | mix | rooms only). A showcase film, `vla-ar4-14-generated-rooms-showcase-720p.mp4`
(2026-12-01): one episode as MuJoCo draws it beside the same frames in a generated room, then the mix policy in
held-out rooms re-rendered at 720 px from the rollouts' states (the policy itself sees 224 px), a slow orbit mid-grip,
and the numbers; its 8 rollouts (seeds 1000000 to 1000007) solved 3, in line with the card's 23 of 50.

**Closing the photoreal track (2026-11-30 PST, the coordinator's decision with the user).** The track is scaled down to
a side check. What stands: on one seed, mixing generated rooms into the simulator's frames (25% of the samples) kept
every simulator score (plain 36 against 33 of 50) and solved 23 of 50 in held-out generated rooms against the standard
policy's 10; open-loop error on FLUX repaints, a generator neither arm trained on, was 33% lower. Rooms alone, without
the simulator's clean frames, fail everywhere, their own training rooms included (1 of 30). Seeds 43 (all three arms)
and 44 (mix) finish training and are carded on the same cells; their numbers are added here and nothing else is
started: not rooms v3 or new rooms, not rooms + 4D RoPE, not the klein training arm, not the which-test study (the
plans above stay as written, unrun).

Honest limits of the result:

- **The rooms are generated, and it shows.** A room is one generated seed image lifted to 3D Gaussians from three
  generated orbit videos (Qwen-Image-Edit seed, Wan2.2-Fun camera videos, MapAnything, gsplat). They have no ceiling
  (the orbits never look up), the generated bench is smaller than the simulator's, so the wrist camera sees past its
  edge near the grip, and the splat is soft: the wrist camera's close views are a blur, and nothing in a room casts a
  shadow on the arm or the objects, which stay the simulator's (composited in front of the room).
- **The test is in generated rooms, not real ones.** Rooms 04 to 07 are held out from training, but they come from
  the same pipeline as rooms 00 to 03, with the same artefacts; a policy can learn the pipeline's look rather than
  "real". The only out-of-pipeline evidence is open loop on FLUX repaints (40 pairs, one seed). Neither is a real
  camera: the real bench and arm decide.
- **One seed** for every closed-loop number above, 50 episodes per cell (the mix arm's 23 of 50 has a 95% interval of
  33 to 60%, the procedural arm's 10 of 50 one of 11 to 33%).
- **The policies' inputs are 224 px**; the films are re-rendered at 720 to 768 px from the rollouts' states, and the
  klein look in the showcase is a repaint for viewing only (no policy saw it).

Films (not in the repo: they show the private arm model): `vla-ar4-13` (phase B, seed 42), `vla-ar4-14` (the
rooms at 720 px), `vla-ar4-15` (the klein showcase: the standard and the mix policy on the same held-out-room episodes,
repainted by FLUX.2-klein; one episode in three looks; the numbers).

**Next: generated rooms on the 4D-position recipe (planned; not run: the track closed, above).** Depth-lifted image tokens with 4D rotary positions are now the default recipe (test 2:
`dp_dinov2_lang_frames_1s_rope4d`, DINOv2, the pick-camera sets with every frame's patch points, holes in about a
sixth of each image in training). Phase B's arms finish as planned on the old recipe (they measure photoreal looks
alone); then three arms on the new one, same trajectories and frame counts, 5M samples, DART 0.6, seeds 42 to 44:
**4D alone** (the pick-camera sets with points; its seed 42 is test 2's run), **rooms + 4D**, **mix + 4D** (rooms as
25% of the samples). Trained and scored with the same code as test 2's run.

*Revised after the seed-42 results (2026-12-01):* two arms, not three: **mix + 4D** against **4D alone**, both on data
drawn with the 2 mm near clip plane (b870bd6; test 2's sets were drawn with the old 5.4 cm plane, so its seed-42 run is
not reused as the baseline), seeds 42 to 44, the trainer's validation loss on held-out val100 episodes of each arm's
own kind after every checkpoint. Rooms-only + 4D is dropped unless the rooms-only arm turns out to fail only in new
rooms; in its own training rooms it fails too (1 of 30, above), so the rooms-only arm's problem is training on rooms alone, not
the held-out rooms. The room copies are drawn again with points from `vfs-photo-replay2` (the pick sets' data code,
f127cb9, with the 2 mm plane added to `build_model`): `photo_room_data.py --points`, 3 copies in rooms 00 to 03, plus
the val100 sets once each.

*Klein in training (added 2026-12-01).* The repaints' look (FLUX.2-klein, region-locked) is the one to train on as
well: a third arm on top of 4D RoPE, **mix + klein**, against mix + rooms and 4D alone. Repainting every frame is out of
reach (about 74k images at ~45 s); a 1 s window needs frame t and t - 20, so repaint on a stride-10 grid (both ends of
every window then on it), front camera first, 300 to 500 episodes: 3,000 to 5,000 images, 38 to 63 GPU-hours, the
geometry check on each and rejected frames dropped, training windows only where both frames are repainted; the points
stay the simulator's (the lock keeps the geometry within 1.5 px). Rooms and path tracing stay as tracks. Also
considered: klein instead of Qwen for the rooms' seed images (one image a room), and FlashWorld (CC BY-NC-SA, image to 3D
Gaussians in seconds) for faster rooms. HunyuanWorld stays out: its licence forbids training on its outputs.

*Klein's role and which tests decide (2026-12-01).* Showcase films use the klein look. In training klein is a
candidate: the mix + klein subset arm on 4D RoPE is kept only if it beats mix + rooms. Decisive tests: closed loop in
held-out path-traced lighting and materials, and closed loop in held-out generated rooms; secondary: open loop on
repaints from a generator the run never trained on (a run trained on klein is tested on another generator's repaints,
never klein's); final: the real bench and arm. A small study then ranks the finished policies under every signal and
measures how well the signals agree (Spearman), with several generators as repaint test sets, to learn which cheap test
tracks the closed-loop ones.

*Validation for the old-recipe runs still to start* (seed 44 of each arm): the eval tree takes main's validation loss
(`PICKUP_VAL_DATASETS`, the loss after each checkpoint with fixed noise); `photo_phase_b.sh train` passes the val100
pick-camera sets (procedural), their room copies drawn once each (rooms), or both (mix), when their shards exist.

What the composites' points must be. A patch's point is the 3D point its centre pixel sees (depth.PatchPoints, from
the depth and the camera's pose), and a composite shows the room where the simulator shows its floor and walls, so the
points must follow what is drawn, not the simulator's scene behind it:

- the arm, the gripper and the objects (drawn from the simulator): the simulator's depth;
- the bench top (the room's bench texture laid on the simulator's bench plane): the simulator's depth, which is that
  plane's;
- the rest of the room (the splat, registered to the simulator's frame in metres): the splat's own rendered depth
  (gsplat's expected depth, already returned by photo_splat.render), valid where the splat covers the pixel (alpha
  0.5 or more) and within depth.FAR;
- nothing (a hole: valid 0) where neither covers it, as a real depth camera leaves holes.

So `photo_room_data.py` gets a points column per camera made from that merged depth with `PatchPoints.lift` (the copy's
own room, so a copy's points differ from another's only on the room's patches), and the `room` scenario hands
`env.get_obs` the same merged depth for the points it sends the policy (the simulator's depth would put a room's
far wall on the simulator's floor). Checks before any run: the merged depth equals the simulator's on every arm,
object and bench pixel; the room's patches lie on the splat's surfaces (a top view of the lifted points against the
splat's means); a run of 30k samples served end to end with points, as test 2's check was. Questions it answers: do
generated rooms still help when geometry alone already closes most of the simulator's look gap, on the FLUX
repaints, the held-out rooms and the report card; and does 4D help the rooms arm on photographs. Built and first
checked (one evaluation layout, held-out room07, its first frame): of the 256 front patches, 236 have the same point
as in the plain simulator (the arm, the objects, the bench) and 20 the splat's (5th to 95th percentile height -0.11 to
-0.04 m: the generated bench's front and below it, where the simulator has nothing within reach: 243 valid patches
plain, 256 in the room); of the wrist camera's, 196 the same and the rest the room's (heights -0.01 to 0.17 m), 234
valid against 180.


**Operations, 2026-11-30.** One GPU of machine B developed a hardware fault ("requires reset", not fixable without
admin rights): the clean `prune` re-render rendering on it stopped at 246 of 256 jobs with its workers spinning and
nothing written for 8 minutes. It was stopped and resumed on another GPU from the 3964 copies already written
(`rerender.py --resume`: a written copy is kept, its look and scenario drawn again and checked clear of the trajectory
without rendering; 48 of 192 remaining jobs in 4.5 minutes). The faulty GPU is out of every launcher. A second near
miss: the pick-camera runs' evaluators were started from the code copy at `c2446bb`, before the pick camera, so they
would have scored the policies on the old far camera; they were restarted from a copy at `8607a76` before the first
checkpoint (the far-camera baselines keep evaluating from `c2446bb`, the camera they were trained on). Two pick-camera
runs without DART data (DINOv2 and DINOv3, seed 42, 5M) were started beside the three DART ones as the DART ablation.
Cleanup: the checkpoints of the seven far-camera pick runs stopped at 06:00 UTC (none cited here) were deleted, 9.0 GB;
their configurations, logs and evaluation results are kept. Films for the user (not in the repo; they show the calibrated
model, public since 2026-11-30): `vla-ar4-02-pick-far-camera-diagnosis.mp4`, the first 8 episodes of the diagnostic re-run of the best
far-camera checkpoint (DINOv3 seed 44, checkpoint 5: 12/50 in its evaluation, 1/8 here), unpicked.

**The pick camera, first checkpoints, and what the camera sees.** At 1 to 1.5M samples (checkpoints 1 to 3 of 10, 50
episodes each) the pick-camera runs solve 0 to 4 of 50; the best, DINOv3 seed 42 at checkpoint 3: 4/50, its first
close on the named object's side of the others in 62% of episodes, a median 104 mm from it (73 mm from the nearest
object), where it closes tracking the object with slope 0.51 (R² 0.43) sideways. Those are no worse than the far-camera
runs at the same checkpoints: 0 to 6 of 50, nearest 28 to 48%, 120 to 182 mm, R² at most 0.14 (all seven far runs,
checkpoints 1 to 4); the far camera's best, 12/50 with the named object closed on in 90% of episodes, came at checkpoint 5.
Measured over 200 clean demonstrations (replayed, the jaws' point and the objects projected into the 224-pixel image):
every object is in both cameras' view at the start; the jaws are in the pick camera's view in 97% of frames and at
every close, but at the start in only 47% (the random start's hand is above the image's top left), against 100% for the
far camera; and a 20 mm span at the target is 5.8 pixels wide in the pick camera (median) against 4.0 in the far one:
1.45 times, not the twice planned. The pick camera is kept for these runs; if they stall below the far camera's 12/50
at checkpoint 5, the next step is the image size where the objects are (a crop of the objects' area at a higher
resolution as a third image, as the plant crop does for the shoots), not another camera pose.

**Two artefacts in the AR4 simulation, fixed (found by the path-tracing work).** (1) The renderer's near clip plane is
MuJoCo's default, 1% of the model's extent: 5.4 cm in these scenes. The wrist camera is 1.9 to 3.1 cm above the bench
at a pick's close, so with back faces culled its image showed the floor *through* the bench at every grip, the moment
that matters most. Now 2 mm (`rig.NEAR_CLIP_M`, AR4 scenes only); checked on wrist frames at the expert's close. Every
AR4 set drawn before has it; the policies trained on them are evaluated with the code they were drawn with, so train
and test agree, but the next round re-draws the pick and prune sets from their recorded commands with the 2 mm plane
(rendering only: the physics, and so the replays, are unchanged). (2) An episode depended on the episodes run before
it in the same process: the arm's inverse kinematics keeps a scratch copy of the simulator, whose other joints (the
jaws, the objects) were left by the last episode and moved its solutions by about 1e-6 rad; a start drawn that way
parted from a fresh process's replay after 19 to 39 frames (stand-in model, three seed pairs). `env.reset` now resets
the arm's scratch data to its state as built and drops its cached starts (`Arm.reset`); after it, an episode run after
another matches a fresh one over every frame (three pairs, `pick_target` and `prune_one`). This is the likely cause of
the 13 DART `prune` episodes that did not replay: their collection's workers ran episodes back to back.

**The pick camera pays off from checkpoint 5 (2.5M samples).** 50 episodes each, random starts, unpicked layouts from
seed 1,000,000 (runs still training, 5M samples in all):

| Run | ckpt 4 | ckpt 5 | ckpt 6 | ckpt 7 | ckpt 8 | best so far |
|---|---|---|---|---|---|---|
| far camera, DINOv2 DART s42 (finished) | 3 | 12 | 17 | 21 | 32 | 32 (ckpt 8; 19 at the end) |
| far camera, DINOv3 DART s44 (finished) | 6 | 12 | 15 | 11 | 17 | 19 (ckpt 9; 14 at the end) |
| pick camera, DINOv2 DART s42 | 7 | 32 | 32 | | | 32 |
| pick camera, DINOv2 DART s43 | 3 | 14 | | | | 14 |
| pick camera, DINOv2 no DART s42 | 17 | 20 | 27 | 24 | | 27 |
| pick camera, DINOv3 DART s42 | 17 | 19 | 27 | 29 | 28 | 29 |
| pick camera, DINOv3 no DART s42 | 6 | 8 | 13 | 11 | 19 | 19 |

Once the policies learn where the object is (named object nearest at the close: 84 to 100% from checkpoint 5), the
median miss falls to 12 to 18 mm on the pick camera against 18 to 45 mm on the far one at the same checkpoints. Seed
spread is large (DINOv2 DART: 32 against 14 at checkpoint 5). DART against no DART is not settled at one seed each.

**The broad-approach situations did not collect.** The broad `prune` sets were collected (2000 clean, 2000 DART, 09:07
to 09:40 UTC, `vfs-ar4-b828fda`, 21 mm pads), but every reach-situation collection (`locked`, `heights`, `pitched`,
`blocked`, clean and DART) stopped with "no shoot of the layout the arm can cut in 400 draws": one layout without a
plan stops the whole collection. Being diagnosed (the 6 mm against the 21 mm pads on the same layouts).

**Transparent huge pages: no gain for training here.** The path-tracing work found the kernel compacting memory at
every huge-page fault (Blender 93% of its CPU time in the kernel) and a no-sudo fix: run the process tree with
`prctl(PR_SET_THP_DISABLE)` (a wrapper, inherited by children). Measured for training on machine B: the same 40k-sample
DINOv2 run on the pick-camera data on one shared GPU, plain, under the wrapper, and plain again: 43.7, 47.0 and 54.0
samples/s (data time 0.46, 0.42, 0.36 s per batch). The difference is inside the run-to-run spread of the loaded machine.
The machine runs huge pages in `madvise` mode, and none of the 40 training and loader processes held a huge page
(AnonHugePages 0 MB), though they spend 32% of their CPU time in the kernel: whatever that is, it is not huge-page
faults. The wrapper is not adopted for training; it stays for Blender.

**The data's code, committed.** The pick-camera sets (`ar4_pick_target_2k_rs_tail10_pc`, `..._dart02_pc`) were drawn
from `ec5b7fb` with uncommitted changes (the pick camera fixed in `env.py`, `rerender.py --from_actions`); main does
not replay those collections (the expert and the arm changed after `ec5b7fb`; seed 129 leaves its recording). That
code is now commit `f127cb9` on branch `data/ar4-pick-pc` (tag `data-ar4-pick-pc`), and the prune sets' (`087129c` with
skip-and-count and `--resume`, neither of which changes a drawn copy) is `4eb73d3` (tag `data-ar4-prune`). The sets'
`info.json` names the commit (`rerender.code_commit`); `rerender.py` records it from now on. The DART `prune` set left
out 13 of 2000 episodes that did not replay (5974 episodes); the clean one none (6000).

## Three tests from the literature (AR4 `pick_target`)

Three changes to the recipe of the AR4 pick runs (frozen DINOv2 at 224 px, 1 s memory, the pick camera, paired looks,
DART demonstrations as 0.6 of the batches, normalisation scale floored at 0.05, 5M samples), each against the same
recipe without it at equal compute, three seeds each (42, 43, 44; a difference of 5 points or less between single seeds
is noise). The baseline is the pick-camera DART run of the port (`dp_dinov2_lang_frames_1s_ar4_pick_target_pc_dart_5m`,
seeds 42 and 43, and seed 44 run here with the same command). Everything runs with the arm model the pick data was made
with (the 6 mm pads), and is evaluated from random starts in front, as the data starts.

| Test | Paper | What changes | Measured on |
|---|---|---|---|
| 1. Scripted-expert DAgger | "Policy-Calibrated DAgger: Offline Calibrated Noise Injection for Imitation Learning", arXiv 2609.30462 | a trained policy drives, the expert labels every frame from the state reached (`collect.py --dagger`, `ScriptedExpert.label`); those labels as 0.25 of the batches beside DART's 0.6; the policy's own per-joint spread about the labels measured (`calibrate_noise.py`) as the noise a DART collection would be given | grip error per axis (median, 90th percentile; height especially), success, seed spread |
| 2. Depth-lifted image tokens, 4D RoPE | "An Empirical Study on What Matters for Viewpoint-Generalizable Policies in Visual Imitation Learning", arXiv 2609.32762 | the DINOv2 patch tokens placed at the 3D point their centre pixel sees (rendered depth, the cameras' calibration), the proprioception and action tokens at the gripper's place by forward kinematics (the action tokens' from the noised chunk), attention rotated by (x, y, z, t) instead of the sequence order; trained with holes in about a sixth of every image | the report card's held-out looks (camera, bench, lighting), plain, and with holes at test |
| 3. Equivariant counterfactual training | "When Instructions Retrieve Trajectories: Diagnosing and Mitigating Generalization Failures in VLA Models", arXiv 2609.39971 | every clean demonstration paired with the expert's demonstration of the same instruction with the named object and another swapped (`--swap_positions`), both in one batch at the same flow time and noise (`pair_batch`; half of a pairs batch counterparts, the samples per step unchanged) | swapped positions (on the training layouts and on new ones), eight phrasings never trained on (`pick_target_novel`), plain |

**Data.** Test 3: 2000 counterparts collected from the clean set's seeds and random starts (2200 attempted, as the
clean set; 178,471 frames, 13 minutes with 40 processes), re-rendered in the pick-camera set's looks and scenario seeds
(`rerender.py --look_order_from`), joined with it frame by frame: 5610 pairs (390 episodes whose seed the expert solved
in only one of the two layouts are left out), 522,678 frames. Test 2: the pick-camera clean and DART sets with every
frame's patch points (`add_points.py --from_actions`, replayed from their recorded commands with the code they were
drawn with, every copy in its own look and scenario seed, so that a moved camera is where its images were drawn; 18
minutes per set), the images untouched, so that the port's runs are this test's baseline; the arm's chain for the
action tokens' places is exported from the model (`kinematics.py`, 0.0001 mm from MuJoCo over 300 poses). The depth
lift is checked against the table's top (flat at its height within the depth buffer's 0.9 to 1.7 mm at a metre) and the
cameras' rays through the objects; the 4D rotation against its relative property and a hand-worked chain.

**Checks before the runs.** A 30k-sample run of the 4D-position policy on 300 episodes trained at 285 samples/s (the
baseline's speed on the same machine) and was served with its points and with holes, end to end; a pairs batch
was drawn through the training pipeline (512 images for 64 samples, the counterparts' actions different from the
samples', 64 samples after pairing).

**What went wrong on the way** (each fixed): the first points and counterparts were made from the far-camera sets
and thrown away when the pick camera replaced it (38 GB deleted); the shared environment imports the training code from
another checkout when a script is run by its path (preprocessing, training), so the runs here set `PYTHONPATH` to their
own; Ray's start timed out under a machine load of 200 to 400 (its dashboard agent), fixed with
`RAY_raylet_start_wait_time_s=600 RAY_agent_register_timeout_ms=600000` (up in 43 s); MuJoCo's EGL device query hung
machine-wide for about 40 minutes (05:08 to 05:47 UTC), stalling every evaluator.

### Results

Report card of the final averaged weights, 100 episodes per cell from random starts, success per seed 42 / 43 / 44;
grip error is the distance from the expert's grip point at the close (median / 90th percentile). Every card ran from
the same evaluation code (2 mm near plane, arm reset) and every arm was trained on data drawn with the 5.4 cm plane
(see "The 3D-features default"), so the arms are compared like for like. The baseline's seed 44 was run here with the
port's command; it was moved to another GPU from its 10th checkpoint after its first GPU, near its memory limit beside
two other trainers, slowed it to about 6 samples/s (resumed from checkpoint 9, about 150 samples/s).

| Arm | Cell | 42 / 43 / 44 | Mean | Spread | Wrong object | Grip mm, median / p90 |
|---|---|---|---|---|---|---|
| baseline | plain | 74 / 64 / 83 | 73.7 | 19 | 0% | 8.8 / 28.7 |
| 4D RoPE | plain | 94 / 89 / 91 | **91.3** | 5 | 0% | **4.0 / 11.5** |
| ECT | plain | 35 / 54 / 72 | 53.7 | 37 | 4% | 13.7 / 32.8 |
| baseline | camera held out | 44 / 36 / 52 | 44.0 | 16 | 1% | 20.3 / 39.3 |
| 4D RoPE | camera held out | 93 / 88 / 91 | **90.7** | 5 | 0% | 3.9 / 12.4 |
| baseline | bench held out | 62 / 59 / 84 | 68.3 | 25 | 0% | 9.4 / 28.9 |
| 4D RoPE | bench held out | 91 / 92 / 93 | **92.0** | 2 | 0% | 3.9 / 9.9 |
| baseline | lighting held out | 47 / 40 / 71 | 52.7 | 31 | 0% | 14.1 / 32.3 |
| 4D RoPE | lighting held out | 89 / 86 / 89 | **88.0** | 3 | 0% | 4.2 / 14.8 |
| 4D RoPE | depth holes at test (17%) | 93 / 92 / 91 | 92.0 | 2 | 0% | 3.8 / 11.7 |
| baseline | swapped, training layouts | 81 / 52 / 79 | 70.7 | 29 | 1% | 9.1 / 26.7 |
| ECT | swapped, training layouts | 36 / 45 / 78 | 53.0 | 42 | 4% | 16.1 / 38.6 |
| baseline | swapped, new layouts | 72 / 62 / 83 | 72.3 | 21 | 0% | 8.9 / 26.4 |
| ECT | swapped, new layouts | 31 / 56 / 77 | 54.7 | 46 | 4% | 14.3 / 35.2 |
| baseline | novel phrasings | 46 / 31 / 35 | 37.3 | 15 | 10% | 17.4 / 53.6 |
| ECT | novel phrasings | 24 / 49 / 48 | 40.3 | 25 | 7% | 16.6 / 39.6 |

The scripted expert on the same cells: plain 94/100 (200 episodes; grip 4.1 / 7.4 mm), swapped new layouts 96/100.

**Test 2, depth-lifted tokens with 4D RoPE: a clear win, adopted as the default.** Every seed beats every baseline
seed in every cell; the held-out looks cost it 0 to 3 points where they cost the baseline 5 to 30, its seeds spread by 5
points or less (the baseline's by 16 to 31), and its grip error is the expert's (4 mm median against 9). Holes in a
sixth of the depth at test cost nothing. What it does not show: real depth (see the depth-noise test below), and each
arm on the near plane it was trained with.

**Test 3, equivariant counterfactual training: no gain in success.** ECT is below the baseline on average on plain
(54 against 74) and on both swap cells (53 and 55 against 71 and 72), with a seed spread of 37 to 46 points (35 to 78
on plain): the pairs batch (half of every batch counterparts) seems to make training less stable rather than
better. On the eight phrasings never trained on it is level in success (40 against 37) and picks the wrong object less
often (7% against 10% of episodes; with two baseline seeds it had looked like half, 7% against 14%). Its held-out
looks were not carded. ECT on the 4D-RoPE recipe is running (below).

**Test 1, DAgger: the first runs had wrong labels; collected again.** The ungated random-label arm at seed 42 scored
1/100 on plain and 1/100 with the camera held out. Probes of the other arms' 9th checkpoints (30 plain episodes):
DAgger on every frame 5/30, the disagreement gate 15/30, random labels 1/30 and 0/30 (checkpoints 9 and 5): so it was
the DAgger data in general, not the random subset or the checkpoint. The normalisation statistics and the shards
(instructions, windows, masks) matched the baseline's. The labels did not: the label minus the command executed, by
time in the episode, showed the expert's gripper label staying open in 47% of all frames, through the policy's close
and lift, and its arm label frozen at one pose for seconds while the policy moved on. The cause: the expert leaves a
waypoint only once its hand comes within 12 mm of it, which its own hand always does; a policy that cuts the corner
from the approach point straight down to the grasp never does, so every later frame was labelled "back up to the
approach, gripper open" (ScriptedExpert.label). Fixed (ae14dd8, with a test that fails on the old code): the plan
moves on with a hand that is past a waypoint along the next move's line (within 3 cm of it), and to the lift once the
target is held. The same 1000 rollouts drawn again (same policy and seeds, 179,878 frames): in solved episodes the
gripper label now disagrees with the policy's command in 8% of frames (the timing of a close), against 47% before; the
remaining disagreement is in failed episodes, where it should be. The policy's spread about the labels
(calibrate_noise) is 0.06 / 0.08 / 0.09 / 0.01 / 0.09 / 0.13 rad per joint, 3 to 6 times DART's 0.02; the gate keeps
the frames where four samples disagree most (median 0.016 rad against 0.009 over all). The seven DAgger trainers on the
wrong labels were stopped and their checkpoints and data deleted. Because the 4D-RoPE recipe is now the default,
DAgger is tested again on it (below) rather than on the old recipe.

**Training speed** (shared GPUs, mean over the run, samples/s): ECT 115 / 207 / 132, 4D RoPE 109 / 178 / 245, the
baseline's seed 44 84 (then 6 on an overfull GPU, 150 after the move), the port's baselines 172 / 158; data time 0.07
to 0.27 s per batch.

**Follow-ups on the 4D-RoPE default** (against `sota_rope4d` 42 to 44; running): ECT on it (`sota_ectrope`), DAgger on
it with the corrected labels (`sota_daggerrope`), and the two tests below (depth noise, real-time chunking).

**Not pursued: LeanWAM** (arXiv 2611.31740, world-model distillation into the policy; their ablation credits it with
+8.8 points on LIBERO-Plus). Estimated before building and skipped (2026-12-01): its stack is separate from ours
(another PyTorch, DeepSpeed and accelerate, LeRobot v2.1 sets with mp4 videos, a 2B video world model as the teacher of
stage 1 and a 1.4B-parameter policy), so trying it means a new environment with packages outside our lockfile, our sets
converted, a policy-server adapter, teacher caches over about a million frames and two 30-epoch stages: 3 to 4 days of
engineering and checks and roughly 150 to 300 GPU-hours on machine B per set of seeds. And stage 1 needs a 3D
reconstruction model released under a non-commercial licence, which this project does not take on.

## Path-traced frames

Started 2026-11-29 (PST), machine B. The question: do demonstrations drawn by a path tracer, with real materials,
real rooms' light and a real camera's faults, give a policy that holds better on benches and cameras it has not seen
(13 to 19 points below the trained ones on the AR4's report card), and later on the real arm, than the rasterised
looks it trains on now? The counter-evidence is taken seriously: Drift (arXiv 2611.31588) found a frozen DINOv3 on
rasterised renders already transfers to a real robot. So the comparison is at equal frame counts, with seeds.

**Method** (`sim/pickup/pathtrace/`). Nothing about the physics changes: each recorded episode is replayed in MuJoCo
from its recorded commands (its states checked bit for bit at every frame, as `rerender.py --from_actions` does), and
at every frame the pose of every geom MuJoCo draws (groups 0 to 2: the arm's links from the model the collection was
made with, the jaws and pads, the objects, the bench, the floor) and both cameras' poses and fields of view are
exported (`export.py`). Blender 4.5 LTS builds one object per geom from MuJoCo's own compiled meshes and primitives
and animates them one keyframe per control step, so the scene is the simulator's scene, frame by frame
(`blender_scene.py`). Each episode then draws a look (`looks.py`): one of 30 training (10 held-out) indoor HDRIs from
Poly Haven, turned and scaled, and 0 to 3 area lights at 2700 to 6500 K; the bench as one of 16 training (6 held-out)
ambientCG wood, plastic, fabric, leather or marble sets, a self-healing cutting mat or a plain laminate; the floor (8
and 2 sets); the arm's parts by their simulator colour as blue anodised aluminium, bead-blasted or brushed aluminium
(the metal sets' roughness and relief, never their paint), white powder coat or print, black anodised parts and
rubber pads; the objects keep their simulator hue (the instruction names it), as plastic, painted or anodised metal;
leaves, where there are any, with subsurface scattering. Cycles path-traces it with the OptiX denoiser, with depth of
field (the wrist camera an OAK-D S2 colour sensor focused on the target, the front a small-sensor camera), and motion
blur over an exposure of 4 to 25 ms ending at the frame. The camera after the lens is numpy (`post.py`): a lagging
centre-weighted auto-exposure with its error (±0.35 stops), auto-white-balance error per channel, the wrist lens's
barrel distortion (k1 -0.02 to -0.10), vignetting, shot and read noise by gain, a tone curve and JPEG at 80 to 95.
The HDRI and material packs are CC0 (`fetch_assets.py`, 254 MB of HDRIs and 224 MB of textures, on the machine only,
never in git); a quarter of each kind is held out by name.

**Alignment** (`align.py`). MuJoCo renders its segmentation and Blender the same frames with every geom an emitter
of its own index, sampled at the pixel's centre; the masks of the gripper (base, jaws, pads) and of the episode's
target are compared. On the private model, 5 episodes (0, 7, 19, 101, 555), every 15th frame and the last, both
cameras, 74 images: the whole image's ids agree in 99.988% of pixels (lowest 99.88%); the gripper IoU 0.995, its
centroid at most 0.34 px off (mean 0.06), 95% of its boundary within 1 px in every image (mean 0.03 px); the target
IoU 0.992, centroid at most 0.59 px off, boundary within 0.7 px; the best integer shift is (0, 0) in every image. On
the public stand-in, 3 episodes, 42 images: IoU 1.000 for both, 0 px. **Within 1 px at 224, as asked.** Two things
had to match MuJoCo's rasteriser for that, and one of them is an artefact of the rasterised training data:

- **The near plane.** MuJoCo clips at 5.4 cm (0.01 of the model's extent) and culls back faces. When the wrist camera
  comes within 5 cm of the bench (it does, at every grip), MuJoCo clips the bench's top, the camera's rays start
  inside the 4 cm slab, the bottom face is culled, and **the rasterised wrist image shows the floor through the
  bench**. Before emulating both, the wrist ids agreed in 48 to 97% of pixels. The id check now emulates them; the
  path-traced images do not: a real lens sees the bench 3 cm away (near clip 1 mm).
- **The floor.** MuJoCo's plane is infinite (drawn to the far plane); the path-traced floor is a room's (12 m), the
  HDRI's room beyond it. Only the id check scales it out.

A field of view bug was caught by eye, not by the check: Blender keeps the focal length when the sensor size changes,
so setting a real sensor for the depth of field narrowed the view five times. The check ran before the optics were
set; the field of view is now set again after the sensor.

**A replay found order-dependent.** With the current code, an episode of a 6-episode stand-in collection (seed 1)
replayed after another one in the same process leaves its recorded states at frame 19; replayed first it reproduces,
and a fresh environment in the same process does not help, so something process-wide carries over. The pick sets'
own replays (the code they were drawn with) were not affected here (5 of 5 in sequence), and every exported frame is
checked against the recorded state; the cause is not found yet.

**Cost** (one L40S, one Blender process, 224 px, front and wrist, the six pick episodes 40 to 45, 530 frames; jobs
after the first): 0.031 s per image at 16 samples per pixel, 0.039 s at 32, 0.048 s at 64, so 0.061, 0.078 and 0.097
s per frame of both cameras. The first render on a machine compiles OptiX's kernels (about 5 minutes, cached). Cycles
on the CPU, for comparison: 0.7 to 1.3 s per image at 16 spp with 16 threads on the loaded machine, 20 to 40 times
slower, and its first call probed every GPU (48 s) until Blender was given none. **A million frames** (both cameras)
at 32 spp: 21.7 GPU-hours (17.0 at 16 spp, 26.9 at 64), 2.7 hours on 8 GPUs. Two Blender processes on one GPU were
not measured: another run took the GPU in the middle of the measurement and it was stopped. The camera pipeline and
JPEG run on the CPU beside it. The full pick data (2000 clean and 2000 DART demonstrations, 364,021 frames) in three
path-traced copies is 1.09M frames, 23.7 GPU-hours; the first 500 of each in three copies, 275,000 frames, 6.0
GPU-hours. Films for the user (not in the repo): `vla-ar4-03-pathtraced-vs-mujoco-spp.mp4`, demonstration 40 as
MuJoCo draws it and path-traced at 16, 32 and 64 spp in one training look.

**Gallery** (the calibrated AR4, stills from the showcase film's frames, 64 spp, front camera at 720p; top: one
recorded state as MuJoCo draws it and as Cycles does; bottom: held-out rooms and benches, the wrist camera inset):
![MuJoCo's rasterised front camera beside the same state path-traced, and two held-out looks with the wrist camera](../docs/assets/pathtrace/gallery_ar4.jpg)
The public stand-in arm's wrist camera sits inside its own housing, which MuJoCo's near plane and culling hide and a
path tracer does not; the AR4's wrist camera is outside it.

**The experiment, at equal frame counts.** The first 500 clean and the first 500 DART `pick_target` demonstrations
(43,598 and 48,068 frames), each in three copies in every arm, so that every arm trains on the same trajectories and
the same 275,000 frames: (a) **raster**, the three copies the pick-camera sets already hold (the plain one and two of
lighting, camera, bench, `bench_random`); (b) **path-traced**, three path-traced copies (training HDRIs and
materials); (c) **mixed**, half and half by frames: the plain rasterised copy of every demonstration, then one
rasterised look and one path-traced copy for the even demonstrations and two path-traced copies for the odd ones
(`compose.py`). The recipe is the pick-camera runs': 1 s memory, DART at 0.6 of each batch, the normalisation's scale
floored at 0.05, 5M samples; frozen DINOv3 first (three seeds per arm), DINOv2 if GPUs allow. Evaluation of the final
averaged weights: sim plain (100 episodes), the report card's held-out looks (`lighting/test`, `camera/test`,
`bench/test`, 50 each), closed loop with path tracing in the loop in held-out HDRIs and materials (`pt_eval.py`, 50),
and open-loop action error on 100 held-out demonstrations (sources 1900 to 1999) drawn rasterised plain and
path-traced in held-out looks (`open_loop.py`).

**Rendering it on a shared GPU** (2026-11-30, from 01:10 PST; machine B's load 200 to 900 on 256 cores, every GPU
training). All 500 clean demonstrations replayed and exported (0 failed). For three hours the render ran at a
fraction of the benchmark, and the main cause was none of the three below: **transparent huge pages**. Blender's
allocator (and numpy, for large arrays) asks the kernel for huge pages (`madvise(MADV_HUGEPAGE)`); with machine B's
memory fragmented (hundreds of GB of page cache, swap in use) the kernel then compacts memory at each such fault. A
bare `blender -b` took 150 s, 0.05 s of it in user space and 150 s in the kernel (strace: the last call before the
stall is the `madvise`), and the render processes spent 93% of their CPU time in the kernel while the GPU read 0%.
Run with huge pages off for the process tree (`prctl(PR_SET_THP_DISABLE)`, inherited, no privileges needed:
`softgl.no_thp`, and the whole queue under the same wrapper), Blender starts in 0.6 s and the two processes hold the
GPU at 90%: about 6 copies (1,050 frames of both cameras) a minute, 0.11 s per frame against the benchmark's 0.078 s
alone on an idle GPU. Any process on this machine that allocates large buffers through numpy, PyTorch or jemalloc may
be paying the same tax. Before that was found:
- **Niceness.** At `nice 10` the Blender processes got one core each and the GPU sat at 0 to 16%: 1.7 s per image.
  At `nice 5` (the benchmark's), 0.33 s per frame of both cameras over two processes.
- **Kernel compiles.** Cycles compiles its OptiX kernels for the features a scene uses, single-threaded, 4 to 24
  minutes on the loaded CPUs, and here nothing kept them between processes (OptiX's own cache stayed at 2 MB). A look
  that brought a new combination (a cutting mat's maths nodes, a subsurface material, a light) stopped a process to
  compile again, and so did **every episode's first frame**: it has no object motion (the keyframes start there), a
  scene without motion is another kernel, and the second frame switched back. Every scene now carries a 1 mm cube 100
  m under the floor that always moves and uses every shader feature the looks use, with a dim light beside it: one
  compile per process.
- **The GPU's other tenant**: the same frames took 3 s per image beside a training run at 98%.

Closed loop with path tracing in the loop works end to end (`pt_eval.py` under `eval.sh`): 3 episodes of a
rasterised-looks DINOv3 pick run at checkpoint 4 (not an arm of this experiment) in held-out looks, 900 frames at
1.34 s each with every frame drawn for the video, 0/3, closing a median 21 mm from the named object. Film for the
user: `vla-ar4-05-pathtraced-closed-loop-test.mp4`.

Showcase film for the user (not in the repo): `vla-ar4-15-showcase-pathtraced-720p.mp4`, 52 s at 720p: one
recorded expert demonstration split-screen (MuJoCo against Cycles, the same states), three more in held-out rooms and
materials with the wrist inset, an orbit around the arm mid-grip; 64 spp, about 3 s per 720p frame on a shared GPU.

**Closed loop in held-out path-traced looks is a decisive test** (decided 2026-11-30 for the photoreal question, beside
held-out generated rooms; open-loop scores on repainted frames are secondary). It is meant to score any policy: a
fixed held-out set of 100 episodes (`pick_target`, test layouts from seed 1,000,000, each episode's look drawn from
seed 30,000,000 + its seed among the held-out HDRIs and materials only), path tracing in the loop (`pt_eval.py`,
32 spp), the final averaged weights. Policies with depth-lifted 4D positions will get their points from the same
Cycles render (the depth pass below), not from MuJoCo. Scores for the photo study of which test signals agree:

| Policy | Recipe | Trained on | Closed loop, held-out path-traced looks (of 100) |
|---|---|---|---|
| `pt_dinov3_pick500_raster_5m_seed43` | DINOv3, 1 s, DART | rasterised looks | pending (first card on 50) |
| `pt_dinov3_pick500_raster_5m_seed44` | DINOv3, 1 s, DART | rasterised looks | pending (first card on 50) |
| `pt_dinov3_pick500_{raster,pt,mixed}_5m_seed42` | DINOv3, 1 s, DART | raster / path-traced / mixed | pending |

**Planned next: path tracing on the depth-lifted 4D-position recipe** (decided 2026-11-30; launched once the three
arms above have their seed-42 results). Depth-lifted image tokens with 4D rotary positions (`rope4d`, from the sota
work) are now the default recipe, so the three arms above measure path tracing on the old one. The follow-up asks the
same question on the new recipe: **4D RoPE on path-traced frames against 4D RoPE alone**, at equal frames, three seeds,
the same evaluations (with points in the loop).
- **The points of a path-traced frame come from the path tracer's own depth**, not MuJoCo's. The geometry is the same,
  but two of MuJoCo's rasteriser rules do not hold for a lens: its 5.4 cm near plane and back-face culling make the
  wrist camera see the floor through the bench when it is within 5 cm of it (every grip), so MuJoCo's depth puts those
  patches 0.76 m too low; and the path-traced wrist image carries barrel distortion (k1 -0.02 to -0.10, up to about 11
  pixels at the corners, most of a 16-pixel patch). A depth-only Cycles pass of each copy (its look's camera, no light,
  1 sample per pixel: cheap) gives the Z pass; the wrist's depth is distorted exactly as its image is (`post.distort`,
  nearest sample), Cycles' distance along the ray is turned into planar depth, and each patch centre is lifted with the
  exported camera pose and field of view (`depth.PatchPoints.lift_pixels`), columns `points_front` and
  `points_wrist` as `add_points.py` writes them. The path-traced copies already written keep their images; only the
  points are added.
- **The baseline** is the 4D-RoPE recipe on the same 500 + 500 demonstrations' rasterised pick-camera copies with
  their points (the sota sets `*_pc_pts`, composed to sources 0 to 499), against the path-traced arm that wins on the
  old recipe (path-traced only, or mixed), in the 4D-RoPE configuration (`dp_dinov2_lang_frames_1s_rope4d`).
- **What it will also measure:** how often MuJoCo's near plane corrupts the default recipe's wrist points (the share
  of wrist patches whose MuJoCo depth disagrees with Cycles' by more than 5 cm), which bears on the default recipe
  itself.

### The AR4 pick phase, closed

2026-11-30, machine B. `pick_target` on the AR4 with the recipe (frozen encoder at 224 px, 1 s memory, paired looks,
random starts in front, 5M samples, normalisation scale floored at 0.05), 11 checkpoints each, every checkpoint on 50
test layouts (seeds from 1,000,000) and 50 validation layouts (seeds from 3,000,000), the two best on 100 test layouts.

| Run | ckpt 5 | best (50 ep.) | final (50 ep.) | 100 ep. |
|---|---|---|---|---|
| far camera, DINOv2 DART s42 | 12 | 32 (ckpt 8) | 19 | |
| far camera, DINOv3 DART s44 | 12 | 19 (ckpt 9) | 14 | |
| pick camera, DINOv2 DART s42 | 32 | 37 (ckpt 8) | 35 | 75 (final), 67 (ckpt 8) |
| pick camera, DINOv2 DART s43 | 14 | 31 (ckpt 8) | 28 | (running) |
| pick camera, DINOv2 no DART s42 | 20 | 30 (ckpt 9) | 27 | 57 (ckpt 8), 55 (ckpt 9) |
| pick camera, DINOv3 DART s42 | 19 | 36 (ckpt 9) | 31 | 55 (final), 55 (ckpt 9) |
| pick camera, DINOv3 no DART s42 | 8 | 25 (ckpt 9) | 19 | 33 (final), 24 (ckpt 9) |

**Close against far camera.** The camera near the objects (20 mm objects 5.8 pixels wide instead of 4.0) is the
largest change of the phase: the best pick-camera run ends at 75/100 (35/50; 37 when the same 50 are run again), the
far-camera runs at 19 and 14/50 (25 and 25 on their report cards' plain cell, the same layouts again). Where the
policies close: named object nearest 94 to 100% at the end on both cameras, median miss 8 to 17 mm on the pick camera
against 18 to 21 mm on the far one.

**DART against no DART (seed 42 only, so not settled).** DINOv2 75 against 55 to 57 of 100, DINOv3 55 against 24 to 33.

**DINOv2 against DINOv3 (seed 42).** DINOv2 ahead with and without DART (75 against 55; 55 against 33).

**Seed spread.** DINOv2 DART seeds 42 and 43: 35 against 28 of 50 at the end, 32 against 14 at checkpoint 5.

**The late drop was mostly 50-episode noise and selection.** The far-camera DINOv2 run's 32 at checkpoint 8 against
19 at the end: the final weights scored 25 on the same 50 layouts in the report card, and the validation layouts pick
checkpoint 10 (27/50 there; 26 on the card's plain cell). The same checkpoint on the same 50 layouts twice differs by
0 to 12 (median 4) across eight pairs, and the checkpoint that looked best on its own test episodes falls back when run
again (DINOv3 no DART, checkpoint 9: 25, then 13; DINOv2 DART checkpoint 8: 37, then 32). The 100-episode rates of the
two best checkpoints are within 2 of each other for three of four runs (DINOv3 no DART: 24 against 33, the later one
better). Rule from here: pick the checkpoint on the validation layouts, report it and the final weights on 100.

**Validation loss against success.** On 20,000 windows of 200 held-out episodes (clean and DART, fixed noise): the
DART runs' held-out loss falls with the training loss and both flatten together (DINOv2 s42: 0.050 at checkpoint 1,
0.032 from checkpoint 8 on; training 0.032), and success rises to checkpoints 8 to 11: no overfitting. Without DART the
held-out loss is lowest at checkpoint 4 (0.071 DINOv2, 0.065 DINOv3) and rises to 0.092 and 0.083 while the training
loss falls from 0.032 to 0.016: the loss says overfitting, but success still rises to checkpoint 8 or 9 and then holds
(part of the gap is the held-out DART half, states a run without DART never saw).

**Report cards (50 episodes per cell).** Far camera, final weights: DINOv2 plain 25, training layouts 25, lighting
seen/unseen 18/20, camera seen/unseen 18/12, bench seen/unseen 29/22, `bench_random` 23; DINOv3 plain 25, 18,
18/16, 20/19, 17/11, 23. The unseen camera (DINOv2) and the unseen bench (DINOv3) are the largest gaps. The
pick-camera runs' cards are running (validation-picked and final checkpoints of all five).

**Pending confirmation, from the sota work:** depth-lifted image tokens with 4D positions reach about 90/100 on held-out
cameras against 44/100 for this recipe (sota tests, not yet in this notebook's tables).

Film: `vla-ar4-10-pick-close-camera-vs-far.mp4` (the pick-camera DINOv2 DART seed 42 run above the far-camera one,
final weights, the first five test layouts in order, failures included).

### The 3D-features default

2026-12-01. On the user's decision ("make the 3d features the new default recipe") the default policy is the
depth-lifted 4D-RoPE one the sota tests brought in (`dp_dinov2_lang_frames_1s_rope4d`: frozen DINOv2 patch tokens
placed at the 3D points their patches see, proprioception and actions at the gripper's place by forward kinematics,
attention rotated by (x, y, z, t), holes in a sixth of each depth image in training; training-pipeline.md 3.1a).

**The evidence (AR4 `pick_target`, pick camera, paired looks, DART 0.6, 5M samples; report card of the final averaged
weights, 100 episodes per cell; the sota agent's runs).** 3D features, seeds 42/43/44: plain 94/89/91, camera held out
93/88/91, bench held out 91/92/93, lighting held out 89/86/89, depth holes 93/92/91, median grip error 4.0/3.8/4.2 mm
(the scripted expert's level). Images only (the recipe before), seeds 42/43/44: plain 74/64/83, camera held out
44/36/52, bench held out 62/59/84, lighting held out 47/40/71, median grip error 8.8 mm over the three (the full table:
"Three tests from the literature", Results).

**What is not tested.** The simulator's depth is perfect apart from the trained holes; the real OAK-D's depth (noise,
missing returns at edges and on dark or shiny surfaces, the wrist camera inside its minimum range at grips) is not, and
the "holes" cell is our only proxy for it. And the data those runs were trained on drew the wrist camera's depth with
MuJoCo's default near clip plane (5.4 cm): at grips the near-clipped bench let the depth see the floor, so those
patches' points sit about 0.76 m too low, exactly at the grip. The policy reached 90/100 despite it; the default is
built on correct geometry from now on: every new data set and its points come from code with the 2 mm plane, and the
pick and prune sets are drawn again with it (their recorded commands replayed, only the rendering changes).
The sota agent's answers (launches log, 2026-12-01 01:26 UTC): every card of the comparison (3D features 42 to 44, the
images-only baselines) ran from the same code (2 mm near plane, arm reset), and both arms were trained on data drawn
with the 5.4 cm plane, so the comparison is like for like; it does not show either arm on the plane it was trained on.
The normalisation statistics come from the image-only sets (the points sets give the same numbers: the points are kept
out of them), cards run with `--random_start --leaf_fix --park_reset`, and nothing else is served beyond the holes
cell's `--depth_holes 0.17`; the default copies these.

**The switch.** `pipeline.sh` defaults to it (a points stage after the re-render, shards with the points at the image
indices, the arm's chain exported per run, a holes cell on the report card). `add_points.py --from_actions` leaves out
and counts a seed whose recorded episode does not replay, and numbers the rest again, as `rerender.py` does. The prune
and prune_one sets are drawn again from a tagged copy of their data code with the 2 mm plane and the points tools
(`data/ar4-prune-v2`, tag `data-ar4-prune-v2`); the broad-approach prune sets already have it (they were drawn with it).
Prune: two old-recipe runs continue as the baseline (DINOv2 DART seed 42, and the run without DART data); the other
five stop at their next checkpoint once the prune points data exists, and three 3D-features prune runs (DINOv2 as the
sota runs, DART, seeds 42 to 44) take their slots; the broad-approach prune run starts on the 3D features directly.

## Throughput

| Model | Machine A (RTX 4090) | Machine B (L40S) |
|---|---|---|
| `dp_vit` / `dp_vit_lang` (4 images) | about 620 samples/s | about 540 samples/s |
| `dp_vit_reactive` / `dp_vit_lang_reactive` (2 images) | not run | about 1100 samples/s alone on a GPU; 570-700 while 4-5 policy servers evaluate on the same GPU |
| `vla_custom` (130M) | 165 samples/s | not yet run |
| `vla_custom_tokens_reactive` (130M, every token, 2 images) | not run | about 260 samples/s; about 190 while its checkpoints are evaluated on the same GPU |
| `vla_qwen` (2.2B, 306M trainable, batch 16) | 49 samples/s | 45-48 samples/s |
| `vla_qwen_tokens_reactive` (2.2B, every token, 2 images, batch 16) | not run | about 62 samples/s; about 35 while its checkpoints are evaluated on the same GPU |
| Language model stage (91M, batch 32, 256 tokens) | 550 samples/s | 520-545 samples/s |

Wall time on machine B, one GPU per run, with every checkpoint evaluated on the same GPU as it appeared: the 5M-sample runs of
`dp_vit_lang_reactive` took 77 to 87 minutes each; the 1.5M-sample single-cube runs took 33 minutes
without history and 53 with.

Policy inference per chunk: 20-65 ms for the 36M policy (`dp_vit`), about 190 ms for the Qwen VLA (machine A).

## Operations

- Without a thread cap, each policy server on the 128-core machine started 256 threads and used
  14-22 cores; twelve of them pushed the load average to 570 and roughly halved training throughput
  (for example 1069 -> 410 samples/s). With `OMP_NUM_THREADS=4` a server has 12 threads and uses
  under one core.
- On a multi-GPU machine the EGL device order differed from `nvidia-smi`'s (two devices in the
  middle of EGL's list were GPUs 0 and 1). MuJoCo 4.0.1 orders EGL devices by
  `CUDA_VISIBLE_DEVICES`, and a render with that variable set to one GPU used that GPU only.
- `uv pip install -e .` after `uv sync` replaced the locked `draccus` 0.11.5 with 0.11.6.
- Collecting 1500 demonstrations took 70 s with 48 simulator processes; 4000 with recoveries took
  272 s with 40.
- Pipeline timings and disk on machine B for the robustness runs of step 8, from the runs' launch logs
  (`tutorial/training-pipeline.md` uses them):
  - the 2000 leaf-fixed `prune` demonstrations (random starts, tail of 10) preprocessed again from their collection
    into shards with the frame 1 s back (`preprocess_1s`): 5 minutes, 57 GB of shards;
  - their paired re-rendering (`rerender.py --copies 2 --include_source`, 6000 episodes) and its 1 s shards: 2 h 32
    min, 172 GB of shards. Two later re-renders of the same source side by side drew 4000 copies each in 28 minutes,
    and had their shards 66 and 76 minutes after the start (136 and 180 GB);
  - `reason_mix_8k_rs_tail10` takes 106 GB of shards;
  - a 20M-sample run of the 1 s memory policy on a frozen encoder at 224 pixels, with every checkpoint evaluated on
    the same GPU as it appeared: 18.5 hours for each of the three DINOv2 runs on paired demonstrations, 15.9 for
    DINOv3 on them; its report card (the 11 situations, 100 episodes each, final averaged weights) on one or two GPUs
    41 to 52 minutes;
  - one checkpoint of such a run, with its averaged weights and optimiser state, takes about 340 MB (a run at its
    eighth of eleven: 2.6 GB); the final checkpoint and its averaged weights alone 253 MB, which is all the cleanup
    after the report card keeps.
- Two evaluations started on the same port both talked to whichever policy server had bound it
  first, and the second one filed the other run's results under its own name: about 40 evaluations here.
  They were found by comparing the checkpoint path each result recorded with its directory, deleted
  and redone. No number in this file comes from them.

## Bugs found and fixed

| Problem | Effect | Fix |
|---|---|---|
| `SimpleVLMProcessor` scaled PIL and numpy images to [0, 1] but left uint8 tensors at 0-255; training fed tensors | the VLM ignored images at inference (captioning 0%) | scale uint8 tensors too; test added |
| Action token appended after the batch padding (`vlm_foundry_backbone`, and the Hugging Face wrapper `vlm_backbone`) | a short instruction is probed one position later, behind a padding token, in a training batch than when served alone | insert it after the last real token; test added. Effect on success not measured |
| `lowdim_past_timesteps or default` treats 0 as unset | with 0 past steps the proprioception input contains the state one step in the future | explicit `is None` check; test added |
| Both VLA recipes condition the action head on one vector | see the `pick_target` tables | `conditioning: all_tokens` for both VLM backbones (`vla_custom_tokens_reactive.yaml`, `vla_qwen_tokens_reactive.yaml`); see the from-scratch VLA and the Qwen backbone in "After the position fix" |
| A dead data-loader worker leaves the trainer waiting forever | runs hang at 0% GPU | `train_resilient.sh` restarts on exit or on a stalled log |
| The rotary position table was computed in bfloat16 under autocast, which keeps 8 significant bits | positions above 256 collapse onto even numbers, above 512 onto multiples of 4: 641 distinct positions out of 2048. In the no-history policy (426 tokens before the actions: one for the noise level, 32 for the instruction, 392 patches, one for the joint state) the 15 action-step tokens, at positions 426-440, shared 8 positions; with history (about 820) 16 shared 4 | the table is computed in float32 and then cast; test added. Effect: see 'The same run before and after the fix' (and the second pair of seeds in 'A second seed, with and without the fix') and the single cube with history |
| Evaluations shared a port (see Operations) | results filed under the wrong run | `eval.sh` takes a free port and waits for its own server; the client stops unless the server reports the checkpoint it asked for; `summarize.py` leaves out results whose recorded checkpoint does not match |
| The previous-action input of a window at the start of a demonstration is filled with a copy of the first action | the expert's first command, which already points at the target, is an input in training and absent when served (see "What the history policy depends on") | `collect.py --hold_steps 1` begins every demonstration with a frame of the robot at rest; it did not help (see 'History, on demonstrations that begin with a hold frame') |
