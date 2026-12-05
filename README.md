<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/codance-dark.png">
    <img src="docs/assets/codance-light.png" alt="CoDance" width="1024">
  </picture>
</p>

<h1 align="center">Aligning Physical Reasoning and Video Generation via Coupled Reinforcement Learning</h1>

<p align="center">
  Yanzhe&nbsp;Hu<sup>*</sup> · Xiang&nbsp;Li<sup>*</sup> · Yuzheng&nbsp;Zhang · Qiuyue&nbsp;Li · Zhijie&nbsp;Deng<sup>†</sup><br>
  <sub><sup>*</sup> Equal contribution &nbsp;·&nbsp; <sup>†</sup> Corresponding author</sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.36916"><strong>Paper</strong></a> ·
  <a href="https://huggingface.co/SJTU-DENG-Lab/CoDance-phy"><strong>Model&nbsp;weights</strong></a> ·
  <a href="https://huggingface.co/datasets/Anates-Labs-Research/Physics-IQ-Verified"><strong>Dataset</strong></a> ·
  <a href="docs/inference.md"><strong>Inference&nbsp;guide</strong></a>
</p>

CoDance trains a vision-language reasoner and a video generator together using feedback from filmed motion. Given an image and an instruction, the reasoner describes what happens next and the generator renders it. This release runs **CoDance-phy** and scores its five-second continuations on **Physics-IQ Verified**.

<p align="center">
  <a href="docs/assets/ramp-comparison.mp4">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/ramp-still.webp">
      <img src="docs/assets/ramp-comparison.webp" width="960" alt="Side-by-side generations of a tennis ball rolling up a cardboard ramp. It stays near the top on the left and rolls back down on the right.">
    </picture>
  </a>
</p>

**Ball on a ramp.** Cosmos3-Nano (left) keeps the ball near the top of the ramp. In CoDance (right), the ball slows on the way up, reverses direction and rolls back onto the table. [Watch at 24 fps](docs/assets/ramp-comparison.mp4)

## Quick start

Start on Linux with Python 3.12 and an NVIDIA GPU. The setup guide covers the environment, model weights and benchmark data. [Set up inference](docs/inference.md)

From the configured checkout, generate the center view of the ramp scene on one GPU. The command writes the MP4 under `outputs/physics_iq_verified/ramp/ramp-bpp-run_01/`.

```bash
CUDA_VISIBLE_DEVICES=0 codance infer --sample-ids 0020 --run-name ramp
```

To evaluate the checkpoint, generate all 198 views and score the completed run.

```bash
codance infer --run-name codance-phy
codance score outputs/physics_iq_verified/codance-phy --workers 2
```

## Results

The released weights score **48.33** on Physics-IQ Verified with newly generated prompts and videos. Each row uses the official evaluator on 66 scenes, three views per scene, at seed 0. The leaderboard reports the mean and standard deviation over four runs. [Evaluation protocol](https://github.com/google-deepmind/physics-IQ-benchmark#physics-iq-verified-workflow)

| CoDance-phy video source | Verified IQ-Score ↑ |
| --- | ---: |
| New prompts and videos from the released weights | **48.33** |
| New videos generated with the archived prompts | 47.97 |
| Archived experiment videos, scored again | 48.16 |

For the per-view prompts, generation settings and replay command, see the [inference guide](docs/inference.md#replay-the-archived-prompts). The paper also reports embodied video generation on RBench and closed-loop planning on WorldArena. [Paper](https://arxiv.org/abs/2611.36916)

## Citation

```bibtex
@misc{hu2026codance,
  title         = {Aligning Physical Reasoning and Video Generation via Coupled Reinforcement Learning},
  author        = {Yanzhe Hu and Xiang Li and Yuzheng Zhang and Qiuyue Li and Zhijie Deng},
  year          = {2026},
  eprint        = {2611.36916},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.36916}
}
```

## License

The CoDance source code is available under Apache-2.0. The model weights, benchmark data and external software carry their publishers’ terms. [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
