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

### Physics-IQ Verified

CoDance leads all three measures of motion overlap with the filmed reference. Its IQ-Score is 7.7 points above PhiZero’s 40.6, the next-highest score in the paper. A vision-language judge used only for evaluation gives CoDance 61.4 out of 100 and Cosmos3-Nano 31.7.

| Model | S-IoU | ST-IoU | W-S-IoU | MSE score | Held-out judge | IQ-Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **CoDance** | **60.2** | **50.0** | **48.3** | 34.5 | **61.4** | **48.3** |
| PhiZero | 57.4 | 36.3 | 26.8 | **41.7** | 33.9 | 40.6 |
| Cosmos3-Super I2V | 46.4 | 49.3 | 34.7 | 27.8 | 36.4 | 39.5 |
| Seedance 2.0 | 57.3 | 33.0 | 41.6 | 24.6 | 41.9 | 39.1 |
| Cosmos3-Nano + SFT | 44.3 | 38.0 | 32.5 | 35.6 | 42.3 | 37.6 |
| MiniMax-H3 Max | 54.9 | 38.2 | 24.5 | 27.2 | — | 36.2 |
| Cosmos3-Nano | 45.2 | 26.5 | 31.3 | 36.3 | 31.7 | 34.8 |
| Grok-Imagine-Video | 52.7 | 21.4 | 35.7 | 29.6 | — | 34.8 |
| Magi-1 24B + GeoPhys | — | — | — | — | — | 33.7 |
| HunyuanVideo 1.5 | 47.1 | 26.9 | 29.7 | 30.0 | 26.7 | 33.4 |
| Wan2.2-I2V-A14B | 51.1 | 20.5 | 28.5 | 28.9 | 33.2 | 32.2 |
| Sora 2 | 37.3 | 27.0 | 26.9 | 14.8 | — | 26.5 |

S-IoU measures spatial motion overlap, ST-IoU includes timing, and W-S-IoU weights regions by motion frequency. Higher is better in every metric, including the reverse-normalized mean squared error (MSE) score. A dash marks an unreported value. [Paper, Table 1](https://arxiv.org/html/2611.36916v1#S4.T1)

### RBench

CoDance leads all five task categories. Seedance 2.0 leads the four robot embodiment categories and scores 66.3 overall. CoDance’s largest gain over Cosmos3-Nano is in manipulation, from 48.5 to 67.2. In one generated sequence, the light goes out as the robot presses the lamp switch. [Figure 5 in the paper](https://arxiv.org/html/2611.36916v1#S4.F5)

| Model | Manip. | Spatial | Multi-entity | Long-horizon | Reasoning | Single-arm | Dual-arm | Quadruped | Humanoid | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CoDance** | **67.2** | **72.6** | **56.2** | **67.7** | **56.7** | 70.0 | 71.8 | 76.6 | 72.3 | **67.9** |
| Seedance 2.0 | 63.4 | 59.0 | 54.7 | 66.5 | 54.5 | **72.8** | **73.4** | **78.2** | **73.8** | 66.3 |
| PF-Cosmos | 58.9 | 69.7 | 51.3 | 60.8 | 53.0 | 69.3 | 70.0 | 72.2 | 69.0 | 63.8 |
| Cosmos3-Nano + SFT | 62.7 | 53.6 | 43.0 | 56.6 | 47.5 | 71.8 | 71.5 | 74.2 | 72.2 | 61.5 |
| Cosmos3-Nano | 48.5 | 57.1 | 45.0 | 57.9 | 45.3 | 64.5 | 65.8 | 75.0 | 69.2 | 58.7 |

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

## Acknowledgements

We thank the NVIDIA Cosmos team for the Cosmos3-Nano base model and Cosmos Framework, and the vLLM and vLLM-Omni contributors for the inference software we use to generate videos. [Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano) · [vLLM](https://github.com/vllm-project/vllm) · [vLLM-Omni](https://github.com/vllm-project/vllm-omni)

We thank the Physics-IQ authors for the filmed experiments and evaluator, and Anates Labs for the Verified dataset. RBench provides the images and instructions for our robot video examples. WorldArena provides the closed-loop planning tasks. [Physics-IQ](https://github.com/google-deepmind/physics-IQ-benchmark) · [Physics-IQ Verified](https://huggingface.co/datasets/Anates-Labs-Research/Physics-IQ-Verified) · [RBench](https://huggingface.co/datasets/DAGroup-PKU/RBench) · [WorldArena](https://github.com/tsinghua-fib-lab/WorldArena)

## License

The CoDance source code is released under Apache-2.0. The CoDance-phy and CoDance-robo model weights are released under OpenMDW-1.1. [Source license](LICENSE) · [Model licenses and third-party notices](THIRD_PARTY_NOTICES.md)
