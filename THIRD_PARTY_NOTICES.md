# Third-party acknowledgments

The CoDance image-to-video pipeline and sampling utilities derive from Think2World.
Their source files retain the ByteDance Apache-2.0 notices.

CoDance inference and scoring use the following external projects.

- vLLM-Omni supplies the Cosmos3 UND/GEN transformer, native I2V pipeline, distributed worker
  and request batching under Apache-2.0. [vLLM-Omni](https://github.com/vllm-project/vllm-omni)
- NVIDIA Cosmos Framework 1.2.2 supplies the multimodal reasoner, processor and sampling API
  under OpenMDW-1.1. [NVIDIA Cosmos Framework](https://github.com/NVIDIA/cosmos-framework)
- The official Physics-IQ evaluator uses Apache-2.0.
  [Physics-IQ benchmark](https://github.com/google-deepmind/physics-IQ-benchmark)

Cosmos3-Nano weights, CoDance checkpoints and benchmark data are distributed separately under
their publishers' terms.

The CoDance-phy reference prompts are model outputs generated from the official Physics-IQ
Verified switch frames and base best-practice descriptions. Anates Labs publishes the Verified
dataset under CC BY 4.0. [Dataset and attribution](https://huggingface.co/datasets/Anates-Labs-Research/Physics-IQ-Verified)

The ramp comparison in the README shows Cosmos3-Nano and CoDance generations from a
Physics-IQ Verified switch frame. The preview and still come from the same five-second comparison.
