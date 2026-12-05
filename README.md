<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/codance-dark.png">
    <img src="docs/assets/codance-light.png" alt="CoDance" width="1024">
  </picture>
</p>

<h1 align="center">Aligning Physical Reasoning and Video Generation via Coupled Reinforcement Learning</h1>

<p align="center">
  Yanzhe&nbsp;Hu<sup>1,2,*</sup> · Xiang&nbsp;Li<sup>1,*</sup> · Yuzheng&nbsp;Zhang<sup>3</sup> · Qiuyue&nbsp;Li<sup>4</sup> · Zhijie&nbsp;Deng<sup>1,†</sup><br>
  <sub><sup>1</sup> Shanghai Jiao Tong University · <sup>2</sup> Huazhong University of Science and Technology<br>
  <sup>3</sup> East China Normal University · <sup>4</sup> The Hong Kong Polytechnic University</sub><br>
  <sub><sup>*</sup> Equal contribution &nbsp;·&nbsp; <sup>†</sup> <a href="mailto:zhijied@sjtu.edu.cn">Corresponding author</a></sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.36916"><picture>
    <source media="(max-width: 365px)" srcset="docs/assets/badges/paper.svg" width="112" height="46">
    <source media="(max-width: 600px)" srcset="docs/assets/badges/paper.svg" width="80" height="33">
    <img src="docs/assets/badges/paper.svg" width="92" height="38" alt="Paper">
  </picture></a>
  <a href="https://huggingface.co/collections/SJTU-DENG-Lab/codance"><picture>
    <source media="(max-width: 365px)" srcset="docs/assets/badges/model.svg" width="112" height="46">
    <source media="(max-width: 600px)" srcset="docs/assets/badges/model.svg" width="80" height="33">
    <img src="docs/assets/badges/model.svg" width="92" height="38" alt="Model">
  </picture></a>
  <a href="https://github.com/AlexHu-1215/CoDance"><picture>
    <source media="(max-width: 365px)" srcset="docs/assets/badges/code.svg" width="112" height="46">
    <source media="(max-width: 600px)" srcset="docs/assets/badges/code.svg" width="80" height="33">
    <img src="docs/assets/badges/code.svg" width="92" height="38" alt="Code">
  </picture></a>
  <a href="https://alexhu-1215.github.io/CoDance-Page/"><picture>
    <source media="(max-width: 365px)" srcset="docs/assets/badges/page.svg" width="112" height="46">
    <source media="(max-width: 600px)" srcset="docs/assets/badges/page.svg" width="80" height="33">
    <img src="docs/assets/badges/page.svg" width="92" height="38" alt="Page">
  </picture></a>
</p>

CoDance trains a vision-language reasoner and a video generator together using feedback from filmed motion. Given an image and an instruction, the reasoner describes what happens next and the generator renders it.

<p align="center">
  <a href="docs/assets/teaser.webp"><img src="docs/assets/teaser.webp" width="1024" alt="CoDance video frames show robots cooking, handling flowers and walking, alongside falling dominoes. Three bar charts compare CoDance with other models."></a><br>
  <em>Figure 1. CoDance generations and benchmark results on Physics-IQ Verified, RBench and WorldArena.</em>
</p>

<p align="center">
  <a href="docs/assets/rbench.mp4">
    <picture>
      <source media="(max-width: 700px) and (prefers-reduced-motion: reduce)" srcset="docs/assets/rbench-reel-still.webp">
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/rbench-gallery-still.webp">
      <source media="(max-width: 700px)" srcset="docs/assets/rbench-reel.webp">
      <img src="docs/assets/rbench-gallery.webp" width="1264" alt="CoDance generations on RBench. A humanoid runs through a stream beside a dog, a robot dances in blue light, and a robot hands a key card to a guest.">
    </picture>
  </a>
</p>

**Embodied video generation on RBench.** A humanoid runs through a stream alongside a dog, a robot turns mid-dance, and a guest takes a key card from a robot’s hand.

## Method

Starting from Cosmos3-Nano, CoDanceRL samples several descriptions of what might happen after a given frame, then generates several videos for each description. It compares each video with the recorded continuation using motion regions and point trajectories. Differences among videos for one description guide the generator. The mean reward for each description guides the reasoner. [Method on the project page](https://alexhu-1215.github.io/CoDance-Page/#method)

<p align="center">
  <a href="docs/assets/codancerl.webp"><img src="docs/assets/codancerl.webp" width="780" alt="CoDanceRL training loop. Each proposed description conditions multiple videos. Physical fidelity and trajectory rewards update both the reasoner and the generator."></a>
</p>

## Quick start

The model collection contains **CoDance-phy** and **CoDance-robo**. The commands below run CoDance-phy on Physics-IQ Verified and score its five-second continuations. Start on Linux with Python 3.12 and an NVIDIA GPU. [Model collection](https://huggingface.co/collections/SJTU-DENG-Lab/codance) · [Set up the environment, weights and data](docs/inference.md)

From the configured checkout, generate the center view of the benchmark’s ball-on-a-ramp scene on one GPU. The command writes the MP4 under `outputs/physics_iq_verified/ramp/ramp-bpp-run_01/`.

```bash
CUDA_VISIBLE_DEVICES=0 codance infer --sample-ids 0020 --run-name ramp
```

To evaluate the checkpoint, generate all 198 views and score the completed run.

```bash
codance infer --run-name codance-phy
codance score outputs/physics_iq_verified/codance-phy --workers 2
```

## Results

We compare the pretrained Cosmos3-Nano model, its checkpoint after supervised fine-tuning (SFT), and CoDance after joint reinforcement learning of the reasoner and generator. [Full benchmark tables](https://alexhu-1215.github.io/CoDance-Page/#results)

| Benchmark | Measure | Cosmos3-Nano | After SFT | CoDance |
| --- | --- | ---: | ---: | ---: |
| Physics-IQ Verified | IQ-Score | 34.8 | 37.6 | **48.3** |
| RBench | Nine-category mean | 58.7 | 61.5 | **67.9** |
| WorldArena | Mean success on two tasks | 14.0% | 22.5% | **41.5%** |

### Physics-IQ Verified

CoDance leads all three measures of motion overlap with the filmed reference. Its IQ-Score is 7.7 points above PhiZero’s 40.6, the next-highest score in the paper. A vision-language judge used only for evaluation gives CoDance 61.4 out of 100 and Cosmos3-Nano 31.7.

| Model | IQ-Score | S-IoU | ST-IoU | W-S-IoU | MSE score | Held-out judge |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **CoDance** | **48.3** | **60.2** | **50.0** | **48.3** | 34.5 | **61.4** |
| PhiZero | 40.6 | 57.4 | 36.3 | 26.8 | **41.7** | 33.9 |
| Cosmos3-Super I2V | 39.5 | 46.4 | 49.3 | 34.7 | 27.8 | 36.4 |
| Seedance 2.0 | 39.1 | 57.3 | 33.0 | 41.6 | 24.6 | 41.9 |
| Cosmos3-Nano + SFT | 37.6 | 44.3 | 38.0 | 32.5 | 35.6 | 42.3 |
| MiniMax-H3 Max | 36.2 | 54.9 | 38.2 | 24.5 | 27.2 | — |
| Cosmos3-Nano | 34.8 | 45.2 | 26.5 | 31.3 | 36.3 | 31.7 |
| Grok-Imagine-Video | 34.8 | 52.7 | 21.4 | 35.7 | 29.6 | — |
| Magi-1 24B + GeoPhys | 33.7 | — | — | — | — | — |
| HunyuanVideo 1.5 | 33.4 | 47.1 | 26.9 | 29.7 | 30.0 | 26.7 |
| Wan2.2-I2V-A14B | 32.2 | 51.1 | 20.5 | 28.5 | 28.9 | 33.2 |
| Sora 2 | 26.5 | 37.3 | 27.0 | 26.9 | 14.8 | — |

S-IoU measures spatial motion overlap, ST-IoU includes timing, and W-S-IoU weights regions by motion frequency. Higher is better in every metric, including the reverse-normalized mean squared error (MSE) score. A dash marks an unreported value. [Paper, Table 1](https://arxiv.org/html/2611.36916v1#S4.T1)

### RBench

CoDance leads all five task categories. Seedance 2.0 leads the four robot embodiment categories and scores 66.3 overall. CoDance’s largest gain over Cosmos3-Nano is in manipulation, from 48.5 to 67.2. In one generated sequence, the light goes out as the robot presses the lamp switch. [Figure 5 in the paper](https://arxiv.org/html/2611.36916v1#S4.F5)

| Category | CoDance | Seedance 2.0 | PF-Cosmos | Cosmos3-Nano + SFT | Cosmos3-Nano |
| --- | ---: | ---: | ---: | ---: | ---: |
| Manipulation | **67.2** | 63.4 | 58.9 | 62.7 | 48.5 |
| Spatial | **72.6** | 59.0 | 69.7 | 53.6 | 57.1 |
| Multi-entity | **56.2** | 54.7 | 51.3 | 43.0 | 45.0 |
| Long-horizon | **67.7** | 66.5 | 60.8 | 56.6 | 57.9 |
| Reasoning | **56.7** | 54.5 | 53.0 | 47.5 | 45.3 |
| Single-arm | 70.0 | **72.8** | 69.3 | 71.8 | 64.5 |
| Dual-arm | 71.8 | **73.4** | 70.0 | 71.5 | 65.8 |
| Quadruped | 76.6 | **78.2** | 72.2 | 74.2 | 75.0 |
| Humanoid | 72.3 | **73.8** | 69.0 | 72.2 | 69.2 |
| Nine-category mean | **67.9** | 66.3 | 63.8 | 61.5 | 58.7 |

The mean weights all five task categories and all four robot embodiments equally. Seedance 2.0 and PF-Cosmos have the highest overall scores among the external baselines. [All models in Table 2](https://arxiv.org/html/2611.36916v1#S4.T2)

### WorldArena

A controller trained for each task maps frozen video-model features to robot actions. Across 100 trials per task, switching from Cosmos3-Nano to CoDance features raises success from 15% to 34% on `adjust_bottle` and from 13% to 49% on `click_bell`. [Paper, Table 3](https://arxiv.org/html/2611.36916v1#S4.T3.fig1)

| Model | Adjust bottle | Click bell | Mean success |
| --- | ---: | ---: | ---: |
| **CoDance** | **34.0%** | **49.0%** | **41.5%** |
| PhysisForcing | 22.0% | 26.0% | 24.0% |
| Cosmos3-Nano + SFT | 21.0% | 24.0% | 22.5% |
| WoW | 20.0% | 21.0% | 20.5% |
| TesserAct | 1.0% | 35.0% | 18.0% |
| Wan2.2-TI2V-5B | 12.0% | 20.0% | 16.0% |
| Cosmos3-Nano | 15.0% | 13.0% | 14.0% |
| RoboMaster | 8.0% | 20.0% | 14.0% |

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
