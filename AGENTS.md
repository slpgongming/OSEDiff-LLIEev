# AGENTS.md

This is the agent-facing English guide for future code development. Keep it synchronized with `AGENTS.zh-CN.md`, which is the Chinese human-facing version for the user.

## Project Goal

This project is a secondary development fork of the original OSEDiff project. The original OSEDiff targets real-world image super-resolution. This project adapts it into an event-guided low-light image enhancement model and aims to support a high-quality computer-vision paper with clear novelty and experimental logic.

Task definition:

- Input: a low-light RGB image `I_low` and temporally/spatially aligned event data `E`.
- Output: an enhanced normal-light RGB image `I_gt` with the same spatial resolution as the input.
- Core constraint: preserve OSEDiff's one-step diffusion efficiency while making a meaningful event-guided low-light enhancement contribution, not just stacking modules.

## Current Repository State

The code repository is located at `D:\CodexProject\develop_OSEDiff\OSEDiff`. The outer workspace also contains:

- `AGENTS.md.docx`: source instructions for this guide.
- `训练&测试结果.xlsx`: existing training/testing result records.
- `Wu 等 - 2024 - One-Step Effective Diffusion Network for Real-World Image Super-Resolution.pdf`: the original OSEDiff paper.

The repository keeps the original OSEDiff structure and adds low-light enhancement plus event-guided branches:

- RGB-only LLE baseline:
  - `train_osediff_lle.py`
  - `test_osediff_lle.py`
  - `dataloaders/lle_dataset.py`
- Current event-guided mainline: Event-FiLM LoRA OSEDiff
  - `train_event_film_lora_osediff.py`
  - `test_event_film_lora_osediff.py`
  - `osediff_event_film.py`
  - `models/event_encoder.py`
  - `models/event_film_lora.py`
  - `models/event_lora_utils.py`
  - `dataloaders/sde_event_film_dataset.py`
  - `train_scripts/train_event_film_lora_stage2.sh`
  - `train_scripts/train_event_film_lora_stage3.sh`
  - `test_scripts/test_event_film_lora_stage2.sh`
  - `test_scripts/test_event_film_lora_stage3.sh`
- Plans and research notes:
  - `plan/Event_FiLM_LoRA_OSEDiff_Baseline_Plan.md`
  - `plan/idea2-1.md`
- Event preprocessing reference:
  - `references/eglol.py`

## Dataset

Development currently uses the indoor subset of the SDE dataset from `Towards Robust Event-guided Low-Light Image Enhancement: A Large-Scale Real-World Event-Image Dataset and Novel Approach`.

Local dataset root:

```text
D:\datasets\SDE_dataset
```

Common subdirectories:

```text
D:\datasets\SDE_dataset\SDE_indoor\sde_in_release\train
D:\datasets\SDE_dataset\SDE_indoor\sde_in_release\test
```

SDE indoor scene layout:

```text
train or test
  i_1/
    low/
      *.png
      *.npz
    normal/
      *.png
  i_2/
    low/
    normal/
```

Important pairing rules:

- Each `i_n` folder is one scene.
- `low/` contains low-light `.png` images and event `.npz` files.
- `normal/` contains normal-light GT `.png` images.
- Low-light images, normal-light images, and event files are usually timestamp-named, but matching files do not necessarily share the same filename.
- Correct pairing is by sorting each relevant folder by filename and matching by the same sorted index.
- Dataset changes must preserve temporal and spatial alignment among RGB, GT, and events.
- Geometric augmentation must share the same crop/flip/resize parameters for RGB, GT, and events.

Event preprocessing should be grounded in `references/eglol.py`. The current Event-FiLM dataset implementation is `dataloaders/sde_event_film_dataset.py`; it handles scene/index pairing, event slicing or voxelization, synchronized cropping, and normalization.

## Development and Training Platforms

Code is edited primarily on the local Windows 11 machine. The local machine has an RTX 5060 and can be used for light checks or some inference, but formal training is usually not done locally.

Formal training runs on a remote Linux computing platform, usually with two 40GB A100 GPUs. Before writing `.sh` training or testing scripts, ask which account will be used because pretrained-model and dataset paths vary by account.

Server separation: the platforms used by `whb`, `slpchen`, `zyx111`, and `zwy` are not the eight-GPU `cjl` server. Do not assume shared filesystems, model/dataset paths, SSH credentials, or runtime environments between these platforms and the eight-GPU server. Confirm the target platform as well as the account before deployment or launch.

Remote account paths:

```text
slpchen
  SD-2-1-base: /public/home/slpchen/stable-diffusion-2-1-base
  train: /public/home/slpchen/EvLight--main/SDE_dataset/SDE_indoor/sde_in_release/train
  test:  /public/home/slpchen/EvLight--main/SDE_dataset/SDE_indoor/sde_in_release/test

hutao
  SD-2-1-base: /public/home/hutao/Chen_Project/PretrainedModel/stable-diffusion-2-1-base
  train: /public/home/hutao/Chen_Project/dataset/SDE_dataset/SDE_indoor/sde_in_release/train
  test:  /public/home/hutao/Chen_Project/dataset/SDE_dataset/SDE_indoor/sde_in_release/test

zyx111
  SD-2-1-base: /public/home/zyx111/Chen_Project/PretrainedModel/stable-diffusion-2-1-base
  train: /public/home/zyx111/Chen_Project/dataset/SDE_dataset/SDE_indoor/sde_in_release/train
  test:  /public/home/zyx111/Chen_Project/dataset/SDE_dataset/SDE_indoor/sde_in_release/test
  SDSD root: /public/home/zyx111/Chen_Project/dataset/SDSD_EvLight_346x260
  Layout matches D:\datasets\SDSD_EvLight_346x260: indoor|outdoor/train|test/pair*/low,normal; retain root manifest.jsonl and preparation_summary.json.

whb
  SD-2-1-base: /public/home/whb/Chen_Project/PretrainedModel/stable-diffusion-2-1-base
  SDE_outdoor root: /public/home/whb/Chen_Project/dataset/SDE_dataset/SDE_outdoor/sde_out_release/
  SDE_indoor root:  /public/home/whb/Chen_Project/dataset/SDE_dataset/SDE_indoor/sde_in_release/
  For train/test subdirectories, append `train` or `test` to the corresponding release root.
  Example indoor train:  /public/home/whb/Chen_Project/dataset/SDE_dataset/SDE_indoor/sde_in_release/train
  Example outdoor train: /public/home/whb/Chen_Project/dataset/SDE_dataset/SDE_outdoor/sde_out_release/train

zwy
  Logging: This account cannot reach W&B. For all future zwy training scripts, save metrics locally on the server with TensorBoard (`--report_to tensorboard` and an output-local `--logging_dir`); do not configure W&B online logging.
  SD-2-1-base: /public/home/zhouweiyu/Chen_Project/PretrainedModel/stable-diffusion-2-1-base
  SDE_indoor root:  /public/home/zhouweiyu/Chen_Project/dataset/SDE/indoor/sde_in_release
  SDE_outdoor root: /public/home/zhouweiyu/Chen_Project/dataset/SDE/outdoor/sde_out_release
  For train/test subdirectories, append `train` or `test` to the corresponding release root.
  Pretrained evaluation models: /public/home/zhouweiyu/Chen_Project/PretrainedModel
  Evaluation files kept there: alexnet-owt-7be5be79.pth, LPIPS_v0.1_alex-df73285e.pth, pt_inception-2015-12-05-6726825d.pth

八卡
  SD-2-1-base: /home/data1/cjl/PretrainedModel/stable-diffusion-2-1-base/
  SDE_indoor root:  /home/data/Chen_data/SDE_dataset/sde_in_release/
  SDE_outdoor root: /home/data/Chen_data/SDE_dataset/sde_out_release/sde_out_release/
  Training results: /home/data1/cjl/OSEDiff_Project/TrainedWeights/
  Test/inference results: /home/data1/cjl/OSEDiff_Project/Test_results/
  Pretrained evaluation models: /home/data1/cjl/PretrainedModel/
  Evaluation files kept there: pt_inception-2015-12-05-6726825d.pth, LPIPS_v0.1_alex-df73285e.pth, alexnet-owt-7be5be79.pth
  For train/test subdirectories, append `train` or `test` to the corresponding release root.
  Example indoor train:  /home/data/Chen_data/SDE_dataset/sde_in_release/train
  Example outdoor train: /home/data/Chen_data/SDE_dataset/sde_out_release/sde_out_release/train
```

Training checkpoints are usually saved under `checkpoints/`. Test/inference results are usually saved under `test_results/` or the explicit `output_dir` passed to the script.

## Research Stages

### Stage 1: RGB-only LLE baseline

Goal: verify whether OSEDiff can perform low-light enhancement without event information.

Characteristics:

- Input is only the low-light RGB image.
- GT is the normal-light RGB image.
- No events are used.
- This is the baseline for all event-guided methods.

Scripts:

```text
train_osediff_lle.py
test_osediff_lle.py
```

### Stage 2: Event modulation branch

The current mainline injects event modulation into selected UNet self-attention projections. The default remains `attn1.to_v`; `--event_lora_targets` can select `q,k,v,out` (`attn1.to_q`, `attn1.to_k`, `attn1.to_v`, `attn1.to_out.0`).

Current Stage 2 semantics:

- Load the full Stage 1 checkpoint.
- Freeze the backbone and Event-LoRA A/B; selected ordinary LoRA groups may be activated and trained through the two independent switches.
- Train `EventEncoder` and the Event-FiLM modulation branch.
- The goal is to let the event branch learn how to modulate an already trained RGB LoRA.

Scripts:

```text
train_event_film_lora_osediff.py --stage 2
train_scripts/train_event_film_lora_stage2.sh
test_scripts/test_event_film_lora_stage2.sh
```

### Stage 3: Joint fine-tuning

Current Stage 3 semantics:

- Initialize from a Stage 2 Event-FiLM checkpoint.
- Jointly train the event branch and the selected Event-LoRA A/B.
- The OSEDiff/Stable Diffusion backbone should remain frozen.
- The goal is to further adapt the LoRA low-rank space to event modulation.

Scripts:

```text
train_event_film_lora_osediff.py --stage 3
train_scripts/train_event_film_lora_stage3.sh
test_scripts/test_event_film_lora_stage3.sh
```

## Current Event-FiLM LoRA Design

Core idea:

- Replace only selected UNet self-attention projections; never replace text cross-attention `attn2`.
- Reshape the ordinary LoRA low-rank feature `z = A(x)` into a spatial feature map.
- Use multi-scale event features from the event encoder to predict spatially varying `dgamma/dbeta`.
- Apply FiLM modulation in the LoRA low-rank space:

```text
z_mod = (1 + s * tanh(dgamma)) * z + s * dbeta
```

- Pass the modulated low-rank feature through LoRA up projection to obtain `lora_out`.
- The last layer of the modulation head should be zero-initialized so Stage 2 starts nearly equivalent to the Stage 1 ordinary LoRA.

Implementation notes:

- Event features are scoped to the current UNet pass. Clear them after forward normally, or after backward when gradient checkpointing needs them for recomputation.
- The current implementation assumes self-attention tokens form a square spatial grid and usually infers `H=W` from `sqrt(N)`. Explicitly handle `H,W` before supporting non-square inputs.
- When migrating Stage 1 PEFT LoRA A/B into Event-LoRA, check projection paths, adapter names, ranks, scaling, and tensor shapes carefully.

Event-LoRA target selection and checkpoint rules:

- `--event_lora_targets auto` uses `v` for a new Stage 1 initialization and inherits the target set from an Event checkpoint. Explicit subsets use `q,k,v,out`; `all` and `none` are also supported.
- `none` leaves all self-attention PEFT LoRA modules unchanged. EventEncoder and event heads do not train in this mode; a Stage 2/3 run must have another trainable generator path.
- Stage 2 freezes Event-LoRA A/B and trains event modulation. Stage 3 trains both. `--unet_lora_active_parts` and `--unet_lora_trainable_parts` independently control the remaining ordinary LoRA by down/mid/up group; trainable groups must be active.
- Inference uses `--unet_lora_parts` for ordinary LoRA. Stage 2/3 inference defaults to `none`; the idea3 inference parser keeps its historical default.
- Resume and ordinary inference require the checkpoint's Event-LoRA target set. Use `--init_from_event_checkpoint` with explicit targets for weights-only migration to a new target set; do not restore an old optimizer or step count across target changes.
- V-only checkpoints without target metadata are interpreted as legacy `v`. Key evidence must agree with the declared target set. The historical V shared-head state keys remain unchanged.
- After building Stage 2, run a zero-init consistency check: Stage 1 output and untrained Stage 2 output should be nearly identical.

- The finetuned regularizer has one fixed policy: inherit the generator's Event-LoRA configuration with independent A/B and event heads; activate/train every ordinary UNet adapter and every Event-LoRA A/B/head while freezing the backbone. Generator stage and ordinary-LoRA masks do not restrict it. Share only detached EventEncoder features; diffusion loss must not update the generator or shared encoder. The regularizer mode CLI/environment switch has been removed. Preserve weights-only legacy initialization, and resume optimizers only when recorded activation/training policy agrees.

### Stage 2/3 training stability and resume

- Keep the modulation delta and its spatial TV connected to the event head. If either `--lambda_mod` or `--lambda_smooth` is nonzero, the trainer rejects `--gradient_checkpointing`. The attention score, softmax and weighted-value operations in the event residual attention path use FP32.
- Optimizer resume requires `event_regularization_mode=differentiable_delta_and_head_l2_v2`. For older or unmarked weights, use `--init_from_event_checkpoint` and a fresh output directory; the new objective has different gradients. Nonfinite inputs, outputs or losses, and BF16/FP32 nonfinite gradients stop all ranks. FP16 gradients use per-optimizer, rank-consistent overflow skipping: unscale/clip at the accumulation boundary, step each healthy optimizer, then update the shared scaler once. Advance only successful optimizers' schedulers; save/restore scaler state and AMP counters. Old checkpoints without scaler state resume with a warning and a fresh scale. Inspect the first reported step, rank, tensor and sample when diagnosing failure. See `docs/event_training_stability.txt`.

## idea8 Event-Structure Feature Guidance

- See `docs/idea8_structure_dps.txt` for the current implementation and runnable workflow. ESG-only code has been removed; the seven historical baseline wrappers now use the idea8 entry with guidance disabled and preserve ordinary LoRA `down,mid,up`.
- `test_idea8_structure_dps.py` defaults to PSNR(Y), SSIM(Y), LPIPS and whole-set FID. Disabling FID or all metrics must be explicit. The new generic shell defaults to `GUIDANCE_STEPS=0`, ordinary LoRA `none`, residual cross-attention, timestep 500, and inherits Event-LoRA targets from the checkpoint.
- Positive guidance currently requires a Stage3 generator without decoder refinement, batch size 1, 256-square input, and a separately trained/calibrated structure checkpoint. Only a transient full-channel feature delta before the last UpBlock is optimized; generator weights are frozen and GT never enters guidance.
- Train the independent structure head, then its confidence head on disjoint calibration scenes. New training defaults to `idea4_compatible`: reuse split-file priority / neighboring-frame slicing, then bin by the first/last events after the shared spatial crop. Keep positive/negative counts separate (10 channels); do not alter the original five-channel inputs. Optional `fixed_window` requires explicit timestamp units/windows. Checkpoints carry the preprocessing mode; old v1 checkpoints without mode remain fixed-window, and resume/calibration cannot switch modes. Timestamp recording coverage is never inferred from the first/last event.
- The user selected generic environment-variable paths for the new idea8 scripts. Preserve existing account defaults in historical wrappers. Full UNet replay is implemented; cached suffix execution is a later optimization, not current behavior.
- Guidance defaults to quadratic soft protection with low/keep weights 1.0/0.5; the hard low/keep budgets remain L1 with thresholds 0.02/0.02. Explicit `l1` with weights 2/1 reproduces the former objective. Candidate histories and incremental JSONL diagnostics are enabled by default. Use `--reproducible_inference` for paired comparisons; CUDA determinism is warn-only because replicate-padding backward is unsupported in torch 2.0.1. A `--sample_manifest` selects validation frames without changing their global indices/seeds.
- Offline target replacement uses explicit `--guidance_target_source gt_oracle` with positive steps and GT evaluation; it is forbidden with `--inference_only`. This diagnostic replaces only the target using the checkpoint's structure operator, freezes original event-derived W/M0/K0, and marks `uses_gt_for_guidance=true`. Default `event` inference remains GT-free. Independent optional observation masks preserve legacy behavior when omitted. Latent/weight/mask hashes and optional float predictions support paired audits; oracle results must never be reported as deployable method performance.
- `train_scripts/` and `test_scripts/` are local-only, ignored directories as requested on 2026-10-25. Keep their local files, but do not force-add them to Git. The Python training/testing entry points remain tracked.
- Structure/confidence training supports single-process and torchrun DDP (CUDA/NCCL; CPU/Gloo for tests). The whb/slpchen wrappers default to two GPUs, batch size 4 per GPU (global 8); the generic wrapper defaults to one process. Distributed validation must never pad/repeat samples; only rank 0 writes outputs. Save each rank's RNG state; epoch resume requires unchanged world size, per-rank batch, workers, seed and device type. Use weights-only initialization when changing world size.
- Training/validation step progress uses `--log_interval` / `LOG_INTERVAL` (default 50, positive integer). Only rank 0 prints; step losses are rank-local and epoch JSON metrics remain globally aggregated. Do not add collectives to the uneven validation loop for logging. The interval may change on resume.
- Structure-head H0/H1 training is documented in `docs/idea8_structure_training.txt`: default `smooth_l1` preserves the old loss; explicit `region_balanced` averages flat/weak/strong GT regions per sample/scale and skips empty regions. Threshold defaults 0.05/0.2 are provisional, not claimed as fitted values; lock common thresholds before formal comparisons. Save last/best, use common region-balanced validation MAE for structure selection and validation MSE for confidence selection, and log per-scale/per-scene errors, bias, flat response and edge matching. Resume inherits and verifies supervision/selection metadata and historical best; legacy resumes start an explicit new selection window. Keep all new validation collectives outside uneven loops. No full-resolution architecture change is included.

## Code Development Requirements

Prepared SDSD-EvLight data is supported by the event-image loader via root manifest detection (indoor|outdoor/train|test). Keep the root manifest.jsonl and preparation_summary.json when moving data. Use --sdsd_frame_policy all, evlight_code (default, [3:-2], dropping the first 3 and last 2 frames per scene), or evlight_readme ([3:-3]) consistently for train/test. SDSD test images/events are center-cropped directly to image_size; SDE keeps its existing preprocessing. See docs/sdsd_preprocessing.txt and scripts/prepare_sdsd.py. Do not treat frame-number filenames as physical timestamps for fixed-window E-SFR guidance.

Priority order for future development:

1. The code must train and test correctly.
2. Runtime efficiency should be reasonable; avoid clearly inefficient data flow or repeated computation.
3. Readability should support continued research iteration.
4. Stay consistent with the existing OSEDiff/Stage 1/Stage 2/Stage 3 structure and avoid unnecessary large rewrites.

Comment requirements:

- Key new or modified code must include Simplified Chinese comments.
- Comments should explain class/function responsibilities, tensor meaning, event representation, shape assumptions, key branches, and non-obvious numeric handling.
- For convolution blocks, attention modules, event encoders, and LoRA modulation modules, annotate input/output channels and shapes where practical.
- Do not generate large uncommented blocks of complex code.

Implementation requirements:

- Training scripts must support breakpoint resume, preferably through `--resume_from_checkpoint` or existing checkpoint recovery logic.
- `.sh` scripts should keep environment-variable overrides, for example `TRAIN_DATA_ROOT="${TRAIN_DATA_ROOT:-...}"`.
- Before writing remote paths into `.sh` scripts, ask which account will be used; do not hard-code one account path as the only option.
- Add early existence checks for local paths, pretrained-model paths, checkpoint paths, and dataset paths where appropriate.
- Only run `git commit` after the user says the run succeeded and explicitly asks for a commit.
- Do not revert user changes. If unrelated dirty changes exist, leave them alone.

### Mandatory two-pass review for training and inference Bash scripts

Before delivering any new or modified training, testing, or inference `.sh` script, complete two separate checks:

1. **Requirements and reference check:** Compare the final script against the user's request and any reference script, parameter by parameter. Verify the account, dataset split and paths, Stage 1/2/3 initialization versus resume, output/checkpoint paths, model/channel settings, every loss weight and learning rate, step/batch settings, and test timestep. Evaluate Bash parameter-expansion defaults as actual values, including their signs: `${LAMBDA_VSD:-0.5}` defaults to positive `0.5`, whereas `${LAMBDA_VSD:--0.5}` defaults to negative `-0.5`. Do not infer equivalence from similar-looking text.
2. **Independent final-file check:** Re-read the saved `.sh` file, check Bash syntax with `bash -n` when Bash is available, and inspect the effective command-line arguments/default values without starting training or inference. Cross-check critical arguments against the Python parser and the conditions that enable losses or model branches; in particular, confirm that intended positive loss weights are positive and actually activate their branches. Check Linux line endings and absence of a UTF-8 BOM. If a remote path, runtime override, or actual launch configuration cannot be verified locally, state that limitation explicitly rather than claiming the run is validated.

Do not hand off a script until both checks pass. In the handoff, briefly report the critical resolved values and any unverified assumptions.

## Debugging Priorities

For training, inference, or metric anomalies, check these first:

1. Whether RGB/GT/events are correctly paired by sorted index within each scene.
2. Whether RGB, GT, and events share exactly the same crop/flip/resize.
3. Tensor shape mismatches, especially `[B,C,H,W]` versus `[B,N,C]` conversions.
4. dtype mismatches, especially under fp16 training/inference across base layers, LoRA layers, and the event branch.
5. Device mismatches.
6. Image normalization range consistency, usually `[-1,1]` for RGB.
7. Event voxel normalization stability, avoiding scale explosions from event-count differences.
8. VAE encode/decode latent scaling consistency.
9. Diffusion timestep assumptions required by the current scheduler/API.
10. Whether LoRA modules are correctly registered, frozen/unfrozen, saved, and loaded.
11. Whether Stage 1 to Stage 2/3 checkpoint key mapping is complete.
12. Whether train/test preprocessing matches.

If training collapses or enhancement quality is poor, analyze data flow, latent statistics, brightness distribution, normalization, consistency checks, and supervision signals before proposing architectural redesigns.

## Dependency Troubleshooting

- `ModuleNotFoundError: No module named 'basicsr'` means the active Python environment used to launch training does not have BasicSR installed. `requirements.txt` includes `basicsr`, so first verify that the training shell activates the intended conda/virtualenv and run `python -m pip show basicsr` inside that same environment.
- If BasicSR is missing, install it in the active environment with either `python -m pip install basicsr` or `python -m pip install -r requirements.txt`. On servers with slow PyPI access, use the site's preferred mirror, for example `python -m pip install basicsr -i https://pypi.tuna.tsinghua.edu.cn/simple`.
- Prefer `python -m pip ...` over plain `pip ...` so the package is installed into the exact Python interpreter that will run training.

## Experiment and Validation Suggestions

Event-guided methods should keep at least these sanity checks:

- correct events / zero events / shuffled events ablation.
- Stage 2 initialization output versus Stage 1 output consistency.
- `mean(abs(dgamma))`, `mean(abs(dbeta))`, `max(abs(dgamma))`, and `max(abs(dbeta))`.
- LoRA output norm and base output norm.
- event activity map and `dgamma/dbeta` visualization.
- scene-wise metrics, not only overall averages.

Common metrics:

```text
PSNR
SSIM
LPIPS
NIQE / MUSIQ / CLIPIQA (optional)
```

Event-related analysis can focus on:

- event-active regions.
- dark regions.
- dark + event-active regions.
- difference maps between the event-guided output and the RGB-only output.

## Requirements Before Modifying Original OSEDiff Logic

Before changing these areas, understand the original OSEDiff paper and the current implementation:

- architecture
- training objectives
- LoRA injection/loading/saving
- latent processing
- diffusion pipeline
- VAE/UNet interaction
- scheduler timestep assumptions

If a change deviates from original OSEDiff design, explain:

- why the deviation is needed.
- the expected benefit.
- the possible risks.
- whether it affects fairness among Stage 1/Stage 2/Stage 3 comparisons.

## Common File Map

```text
README.md                         Original OSEDiff usage notes
PROJECT_PROGRESS.md               Early LLE progress notes; may have encoding issues, reference only
osediff.py                        Original/basic OSEDiff model path
osediff_event_film.py             Current Event-FiLM model path
train_osediff_lle.py              RGB-only LLE training
test_osediff_lle.py               RGB-only LLE testing
train_event_film_lora_osediff.py  Event-FiLM Stage 2/3 training
test_event_film_lora_osediff.py   Event-FiLM testing and ablation
dataloaders/sde_event_film_dataset.py  SDE indoor + events dataset
models/event_encoder.py           Multi-scale event encoder
models/event_film_lora.py         Event-FiLM LoRA module
models/event_lora_utils.py        LoRA replacement, event feature setting, save/load helpers
train_scripts/                    Linux training scripts
test_scripts/                     Linux/remote testing scripts
plan/                             Research plans and implementation notes
references/eglol.py               Event preprocessing reference
```

## Server Upload Packaging Workflow

Use this workflow when the user asks for a reduced, server-ready copy of the repository and a ZIP archive for upload.

Required information from the user:

- New package folder name.
- Target server account, used to select the correct pretrained-model and dataset paths in the shell scripts.
- The exact checkpoint folders or files under `OSEDiff/checkpoints/` that must be included.

Optional information:

- Additional free-form text to record in the package metadata file.

If any required item is missing, remind the user and obtain it before packaging. The additional text is optional and may be left empty.

Packaging procedure:

1. Treat `D:\CodexProject\develop_OSEDiff\OSEDiff` as the source repository. Create the requested package folder as a sibling under `D:\CodexProject\develop_OSEDiff`.
2. Copy the repository code and supporting files into the new folder. Exclude `.git`, `experience`, `asserts`, all `__pycache__` or `pycache` directories, and the source `checkpoints` directory during the main copy.
3. Create `checkpoints/` in the package and copy only the checkpoint folders or files explicitly named by the user. Treat this as a whitelist: do not include any other weights.
4. Update the relevant training or testing `.sh` files inside the source repository for the requested server account while preserving environment-variable overrides. Use the account paths documented in the Development and Training Platforms section. Apply any run settings explicitly supplied by the user, then ensure the packaged copy contains the updated scripts.
5. Before archiving, inspect every packaged `.sh` file that may be executed on Linux at the byte level. It must use LF line endings, contain no CRLF or bare carriage returns, and have no UTF-8 BOM. Convert and re-check any failing file. A Git line-ending warning is not proof of the bytes on disk; trust the byte-level check.
6. Add `PACKAGE_INFO.txt` at the package root, encoded as UTF-8 without BOM. Record at least:
   - `Package date (Beijing time)`: the actual packaging date and time in `Asia/Shanghai`, preferably `YYYY-MM-DD HH:mm:ss +08:00`.
   - `Branch`: the source repository branch from `git branch --show-current`.
   - `Commit`: the full hash of the latest source commit from `git rev-parse HEAD`.
   - `Additional information`: the user's optional text, or a clear empty value such as `None`.
7. Create `<package-folder-name>.zip` beside the package folder. The ZIP must contain the package folder as its single top-level root.
8. Reopen and inspect the completed ZIP rather than trusting archive creation alone. Verify:
   - excluded directories are absent.
   - only the user-approved checkpoint whitelist is present.
   - `PACKAGE_INFO.txt` is present and contains the correct date, branch, commit, and optional text.
   - packaged shell scripts are still LF-only and BOM-free.
   - archive entry paths are valid and consistently represented.
9. Report the package folder path, ZIP path, included checkpoints, package date, branch, full commit hash, ZIP size, and SHA-256 checksum. Do not run training or inference as part of packaging.

## Collaboration Preferences

- If the user asks for a fix plan first, provide a reviewable plan and wait for approval before editing.
- If the user explicitly asks to implement a plan, execute it directly.
- If the user provides a traceback or command, prioritize the exact failing layer and the smallest viable fix.
- If explaining parameters such as `modulation_scale`, `lambda_edge`, `lambda_mod`, `lambda_smooth`, or `control_*`, explain from the current implementation path rather than guessing from the name.
- If the user says not to run code, only edit files and provide runnable commands; do not start training or inference.
- When answering code questions, prefer references to specific files and functions.

- H2/H3 use explicit `--head_variant full_detail`: a stride-1 shallow event branch fused with upsampled half-resolution context before full-resolution prediction. H2 keeps Smooth L1; H3 uses regional balancing. Default `half` and legacy checkpoint outputs remain compatible. Checkpoints record the variant; loading inherits it and rejects explicit mismatches. Preserve preprocessing/operator, shared initialization, training budget and split; recalibrate confidence for each new structure best.

- H1 Stage4 is explicit via `train_idea3_decoder_refinement.py --h1_structure_checkpoint`: frozen FP32 per-sample H1 guidance with refinement disabled captures only accepted latents, then detaches them for outer decoder-fusion training. Keep Stage3/H1/HDRev frozen; cLoRA uses 5 bins, HDRev uses bin0, H1 keeps its original 10-channel view. Save/check the pipeline metadata and H1 bundle on resume; subsequent inference must use the same H1-before-refinement path. See `docs/idea8_h1_stage4.txt`.

- For the no-H1 Stage4 ablation, use explicit `--frozen_backbone_fp32 --global_step_lr_schedule --h1_guidance_steps 0` without a structure checkpoint. Load paired fusion initialization with `--decoder_refinement_init_checkpoint` for a fresh run only; validate Stage3/HDRev/topology/seed and restore post-initialization RNG. Keep the running H1 source snapshot unchanged.

- Full-decoder H1 Stage4 training is explicit via `--h1_decoder_path full_refinement`: temporarily freeze all current weights for each sample's inner solve through the complete decoder, detach the accepted latent, then restore fusion gradients for the outer GT loss. Keep all four decoder layers active and inner/outer refinement precision/strength identical; disable inner autocast weight caching. Record pipeline v2 and reject legacy optimizer resume. The sweep entry's `auto` mode inherits the training guidance path. See `docs/idea8_h1_stage4.txt`.

- Joint H1/refinement fine-tuning uses the separate `train_joint_h1_refinement.py` entry. Freeze Stage3/HDRev/d0 and a complete initial H1 teacher; update only d123 and the student structure branch. The teacher, including shared features, supplies fixed confidence/masks. Preserve one-step higher-order gradients and GT-free candidate acceptance; GT supervises only the outer image/structure losses. Save the `joint-h1-refinement-v1` bundle with both student and teacher, never load it as an ordinary Stage4 or single-head checkpoint. Validate image-loss-to-H1 gradients, frozen parameter equality, two-rank synchronization and resume before launch. See `docs/idea8_joint_h1_refinement.txt`.
