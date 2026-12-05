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
  <a href="docs/assets/rbench.mp4">
    <picture>
      <source media="(max-width: 700px) and (prefers-reduced-motion: reduce)" srcset="docs/assets/rbench-reel-still.webp">
      <source media="(prefers-reduced-motion: reduce)" srcset="docs/assets/rbench-gallery-still.webp">
      <source media="(max-width: 700px)" srcset="docs/assets/rbench-reel.webp">
      <img src="docs/assets/rbench-gallery.webp" width="1264" alt="CoDance generations on RBench. A humanoid runs through a stream beside a dog, a robot dances in blue light, and a robot hands a key card to a guest.">
    </picture>
  </a>
</p>

**Embodied video generation on RBench.** A humanoid runs through a stream alongside a dog, a robot turns mid-dance, and a guest takes a key card from a robot’s hand. [Watch all three clips in 720p](docs/assets/rbench.mp4)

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

The paper evaluates physical motion, robot video generation and closed-loop planning. The WorldArena controller uses features from a frozen video model. [Benchmark tables and video comparisons](https://alexhu-1215.github.io/CoDance-Page/#results)

| Benchmark | Measure | Cosmos3-Nano | CoDance |
| --- | --- | ---: | ---: |
| Physics-IQ Verified | IQ-Score | 34.8 | **48.3** |
| RBench | Mean score across nine categories | 58.7 | **67.9** |
| WorldArena | Mean success on two planning tasks | 14.0% | **41.5%** |

### Reproducing CoDance-phy at seed 0

The released weights score **48.33** on Physics-IQ Verified with newly generated prompts and videos. Each row uses the official evaluator on 66 scenes, three views per scene, at seed 0. The leaderboard reports the mean and standard deviation over four runs. [Evaluation protocol](https://github.com/google-deepmind/physics-IQ-benchmark#physics-iq-verified-workflow)

| CoDance-phy video source | Verified IQ-Score ↑ |
| --- | ---: |
| New prompts and videos from the released weights | **48.33** |
| New videos generated with the archived prompts | 47.97 |
| Archived experiment videos, scored again | 48.16 |

The inference guide includes the per-view prompts, generation settings and replay command. [Replay the archived prompts](docs/inference.md#replay-the-archived-prompts)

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
