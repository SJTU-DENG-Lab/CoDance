# CoDance-phy inference

Run the released CoDance-phy weights on Physics-IQ Verified, from a single camera view to the full 198-video evaluation. [Project overview and results](../README.md)

## Set up the environment

Use Linux, Python 3.12 and an NVIDIA GPU. The release was verified on NVIDIA L20D GPUs with driver 580.105.08 and PyTorch 2.11.0 with CUDA 13.0. On Ubuntu 24.04, `sudo apt-get install git ffmpeg python3.12-venv` supplies Git, `ffmpeg`, `ffprobe` and virtual environment support.

Clone CoDance and run the remaining commands from its root directory.

```bash
git clone https://github.com/AlexHu-1215/CoDance.git
cd CoDance
```

Fetch the Cosmos Framework 1.2.2 inference source and the official Physics-IQ 1.1.0 evaluator at the pinned revisions. The evaluator checkout also supplies the descriptions CSV. [Cosmos Framework revision](https://github.com/NVIDIA/cosmos-framework/commit/c7b3de50c0cac475df6a42dea447d5224e9d1ac5) · [Physics-IQ revision](https://github.com/google-deepmind/physics-IQ-benchmark/commit/34f51753bb8d818b57a93411bd2d881539118309)

```bash
mkdir -p third_party/cosmos-framework data/physics-iq-benchmark
git -C third_party/cosmos-framework init -q
git -C third_party/cosmos-framework fetch --depth 1 https://github.com/NVIDIA/cosmos-framework.git c7b3de50c0cac475df6a42dea447d5224e9d1ac5
GIT_LFS_SKIP_SMUDGE=1 git -C third_party/cosmos-framework checkout -q --detach FETCH_HEAD
git -C data/physics-iq-benchmark init -q
git -C data/physics-iq-benchmark fetch --depth 1 https://github.com/google-deepmind/physics-IQ-benchmark.git 34f51753bb8d818b57a93411bd2d881539118309
GIT_LFS_SKIP_SMUDGE=1 git -C data/physics-iq-benchmark checkout -q --detach FETCH_HEAD

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -c constraints.txt '.[gpu]' ./data/physics-iq-benchmark
```

CoDance loads the Cosmos modules directly from `third_party/cosmos-framework`. The Python package supplies the inference profile and rewrite prompt. Dataset, model and output paths resolve from the directory where you run the commands.

## Download Physics-IQ Verified

Accept the dataset access conditions on Hugging Face and sign in with the same account. If you use a fine-grained token, enable read access to public gated repositories you can access. Download the switch frames for inference, the 24 FPS reference videos and masks for scoring, and the 30 FPS reference filenames used by the evaluator. [Physics-IQ Verified dataset and access form](https://huggingface.co/datasets/Anates-Labs-Research/Physics-IQ-Verified)

```bash
hf auth login
hf download Anates-Labs-Research/Physics-IQ-Verified --repo-type dataset \
  --local-dir data/physics-IQ-benchmark-verified \
  --include 'switch-frames/*.jpg' --include 'split-videos/testing/24FPS/*.mp4' \
  --include 'split-videos/testing/30FPS/*.mp4' --include 'video-masks/real/24FPS/*.mp4'
```

## Download CoDance-phy

Run both commands in the source directory. The first fetches the Cosmos configuration, tokenizer and inference assets. The second fetches the complete, merged CoDance-phy weights and their shard indices into the same directory. The default profile loads this directory directly. [CoDance-phy weights](https://huggingface.co/SJTU-DENG-Lab/CoDance-phy) · [Cosmos3-Nano configuration and tokenizer](https://huggingface.co/nvidia/Cosmos3-Nano)

```bash
hf download nvidia/Cosmos3-Nano --local-dir weights/CoDance-phy \
  --include '*.json' --include '*.txt' --include '*.jinja' \
  --exclude '*.safetensors.index.json'
hf download SJTU-DENG-Lab/CoDance-phy --local-dir weights/CoDance-phy
```

Allow about 37 GiB for these inputs. The model weights occupy 32.5 GiB (34.9 GB) and the four benchmark file groups occupy 3.6 GiB. Allow additional space for the Python environment, download cache and generated videos. If you keep the prepared model elsewhere, pass `--checkpoint /path/to/CoDance-phy` to `codance infer`.

## Generate one view

The ball-on-a-ramp scene has three official view IDs. Use `0019` for the left camera, `0020` for the center or `0021` for the right. To preview the center view on GPU 0, run the following from the source directory.

```bash
CUDA_VISIBLE_DEVICES=0 codance infer --sample-ids 0020 --run-name ramp
```

The generated video is `outputs/physics_iq_verified/ramp/ramp-bpp-run_01/0020_perspective-center_trimmed-ball-ramp.mp4`. Its per-view record is `records/0020.json` inside the same output folder. Pass a comma-separated list to `--sample-ids` to render several views.

## Generate and score the full benchmark

The default run covers 66 scenes from three viewpoints, at seed 0. Score the run once all 198 videos are present.

```bash
codance infer --run-name codance-phy
codance score outputs/physics_iq_verified/codance-phy --workers 2
```

The launcher uses all visible GPUs, one worker per GPU. A scheduler's `CUDA_VISIBLE_DEVICES` allocation takes precedence. To change paths or sampling settings, copy the profile, edit it and pass `--config your-profile.yaml`. Run `codance infer --print-config` to inspect the resolved paths before generation. [Default profile](../configs/physics_iq_verified_codance_phy.yaml)

For each view, the merged model rewrites the official description using the switch frame and produces a Cosmos V4.2 best-practice prompt. It generates 121 frames at 1280 × 720 with 35 UniPC steps, CFG 6 and flow shift 10. The saved MP4 contains the 120 continuation frames at 24 FPS. The run directory holds the resolved configuration, per-view prompts and generated videos.

Each invocation of `codance score` runs the official evaluator on all 198 videos. It creates a fresh mask cache and a results directory under the run's `scores/`, then prints the verified IQ-Score on a 100-point scale and the path to the metrics JSON. The reported value is `100 × final_score_view`. Omit `--workers` to compute the official metrics sequentially.

To continue an interrupted run, use the same name and working directory.

```bash
codance infer --run-name codance-phy --resume
```

## Replay the archived prompts

The archived CoDance-phy experiment used saved model-generated prompts. To regenerate its video stage with the same inputs, pass `--reference-prompts`. The bundled JSONL pairs each official view ID with its model rewrite and final best-practice prompt. This command uses those prompts and the downloaded switch frames to generate new videos. [Recorded prompts](../src/codance/configs/references/codance_phy_seed0.jsonl) · [Physics-IQ Verified dataset](https://huggingface.co/datasets/Anates-Labs-Research/Physics-IQ-Verified)

```bash
codance infer --run-name codance-phy-replay --reference-prompts
codance score outputs/physics_iq_verified/codance-phy-replay --workers 2
```

## Verification

For the release verification, we downloaded the public CoDance-phy weights and ran the default profile on eight NVIDIA L20D GPUs in a fresh Python 3.12 environment. All 198 prompt records and all 198 encoded H.264 video streams matched the run with the original merged checkpoint on the same host. The replay and archived-video scores come from earlier evaluations of those video sets with the same official scorer. [Release results](../README.md#results)
