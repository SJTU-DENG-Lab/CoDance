"""CUDA checks for joint checkpoints, conditioning, AR attention, and benchmark outputs."""

import csv
import json
import math
from types import SimpleNamespace

import av
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import save_file

from codance.config import FIXED_I2V_PREFIX, load_inference_config
from codance.data.physics_iq import load_physics_iq
from codance.inference.physics_iq_verified import infer_cases, model_args
from codance.models.cosmos3.attention import reasoner_attention
from codance.models.cosmos3.conditioning_lora import ATTN_NAME_MAP, inject_cosmos_conditioning_lora
from codance.models.cosmos3.decoding import generate_replica_text
from codance.models.cosmos3.lora import (
    DEFAULT_REASONER_LORA_TARGETS,
    inject_cosmos_reasoner_lora,
    iter_lora_parameters,
)
from codance.models.cosmos3.runtime import CosmosRuntime


def test_official_verified_input_contract(tmp_path):
    path = tmp_path / "descriptions.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["scenario", "category", "description", "generated_video_name"])
        writer.writeheader()
        for index, view, take in [(2, "center", 1), (199, "left", 2), (1, "left", 1)]:
            writer.writerow(
                {
                    "scenario": f"{index:04d}_perspective-{view}_take-{take}_trimmed-block.mp4",
                    "category": "motion",
                    "description": FIXED_I2V_PREFIX + " The block slides.",
                    "generated_video_name": f"{index:04d}_generated_video.mp4",
                }
            )
    samples = load_physics_iq(path, tmp_path)
    assert [sample["sample_id"] for sample in samples] == ["0001", "0002"]
    assert samples[0]["source_prompt"] == "The block slides."
    assert samples[0]["benchmark_prompt"] == FIXED_I2V_PREFIX + " The block slides."
    assert samples[0]["video_name"] == "0001_generated_video.mp4"
    assert (
        samples[0]["image_path"]
        == tmp_path / "switch-frames/0001_switch-frames_anyFPS_perspective-left_trimmed-block.jpg"
    )


class ConditioningGenerator(torch.nn.Module):
    def __init__(self, reasoner_layer):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(1.0, device="cuda"))
        layer = torch.nn.Module()
        layer.self_attn, layer.mlp = torch.nn.Module(), torch.nn.Module()
        for name in DEFAULT_REASONER_LORA_TARGETS:
            parent = "self_attn" if name in ATTN_NAME_MAP else "mlp"
            destination = ATTN_NAME_MAP.get(name, name)
            linear = torch.nn.Linear(8, 8, bias=False, device="cuda")
            linear.weight.data.copy_(getattr(getattr(reasoner_layer, parent), name).weight)
            setattr(getattr(layer, parent), destination, linear)
        self.language_model = torch.nn.Module()
        self.language_model.layers = torch.nn.ModuleList([layer])
        self.cache_resets = 0

    def reset_cache(self):
        self.cache_resets += 1

    def features(self, hidden):
        attention = self.language_model.layers[0].self_attn
        return attention.to_k(hidden), attention.to_v(hidden)

    def forward(self, hidden):
        key, value = self.features(hidden)
        return F.scaled_dot_product_attention(hidden.unsqueeze(1), key.unsqueeze(1), value.unsqueeze(1)) * self.gain


def test_joint_checkpoint_publishes_trained_reasoner_features(tmp_path):
    reasoner = torch.nn.Module()
    reasoner.model = torch.nn.Module()
    layer = torch.nn.Module()
    layer.self_attn, layer.mlp = torch.nn.Module(), torch.nn.Module()
    for name in DEFAULT_REASONER_LORA_TARGETS:
        parent = layer.self_attn if name in ATTN_NAME_MAP else layer.mlp
        setattr(parent, name, torch.nn.Linear(8, 8, bias=False, device="cuda"))
    reasoner.model.layers = torch.nn.ModuleList([layer])
    generator = ConditioningGenerator(layer)
    inject_cosmos_reasoner_lora(reasoner, rank=2, alpha=4)
    wrappers = inject_cosmos_conditioning_lora(generator, rank=2, alpha=4)["wrappers"]
    runtime = CosmosRuntime.__new__(CosmosRuntime)
    runtime.module, runtime.reasoner_runtime = generator, SimpleNamespace(model=reasoner)
    runtime.conditioning_wrappers = wrappers
    hidden = torch.randn(1, 4, 8, device="cuda")
    base_output = generator(hidden).detach().clone()
    checkpoint = tmp_path / "epoch_0001"
    (checkpoint / "generator").mkdir(parents=True)
    torch.save(generator.state_dict(), checkpoint / "generator/model.pt")
    with torch.no_grad():
        for _, parameter in iter_lora_parameters(reasoner):
            parameter.normal_(0, 0.2)
    trained = {name: parameter.clone() for name, parameter in iter_lora_parameters(reasoner)}
    (checkpoint / "reasoner").mkdir()
    save_file(
        {name: tensor.detach().cpu() for name, tensor in trained.items()},
        checkpoint / "reasoner/reasoner_lora.safetensors",
        metadata={"rank": "2", "alpha": "4"},
    )
    (checkpoint / "snapshot.json").write_text(
        json.dumps(
            {
                "generator_model": "generator/model.pt",
                "reasoner_adapter": "reasoner/reasoner_lora.safetensors",
            }
        )
    )
    (tmp_path / "latest.json").write_text(json.dumps({"checkpoint": "epoch_0001"}))
    config = load_inference_config("configs/physics_iq_verified.yaml", checkpoint=tmp_path / "latest.json")
    inference_args = model_args(config, local_rank=0, master_port=12345)
    assert inference_args.reasoner_lora_adapter == checkpoint / "reasoner/reasoner_lora.safetensors"
    assert inference_args.cosmos_sft_checkpoint is None
    with torch.no_grad():
        generator.gain.fill_(9)
        for _, parameter in iter_lora_parameters(reasoner):
            parameter.zero_()
    runtime.load_joint_checkpoint(tmp_path / "latest.json")
    assert generator.cache_resets == 1
    assert generator.gain.item() == 1
    for name, parameter in iter_lora_parameters(reasoner):
        torch.testing.assert_close(parameter, trained[name], rtol=0, atol=0)
    key, value = generator.features(hidden)
    torch.testing.assert_close(key, layer.self_attn.k_proj(hidden), rtol=0, atol=0)
    torch.testing.assert_close(value, layer.self_attn.v_proj(hidden), rtol=0, atol=0)
    assert (generator(hidden) - base_output).abs().max().item() > 0.01
    assert all(
        not parameter.requires_grad for wrapper in wrappers.values() for parameter in (wrapper.lora_A, wrapper.lora_B)
    )


def test_sdpa_matches_gqa_prefill_and_cached_decode():
    attention = torch.nn.Module()
    attention.num_attention_heads, attention.num_key_value_heads, attention.head_dim = 4, 2, 2
    attention.scaling = 1 / math.sqrt(2)
    attention.q_norm, attention.k_norm = torch.nn.Identity(), torch.nn.Identity()
    attention.q_proj = torch.nn.Linear(8, 8, bias=False, device="cuda", dtype=torch.float64)
    attention.k_proj = torch.nn.Linear(8, 4, bias=False, device="cuda", dtype=torch.float64)
    attention.v_proj = torch.nn.Linear(8, 4, bias=False, device="cuda", dtype=torch.float64)
    attention.o_proj = torch.nn.Linear(8, 8, bias=False, device="cuda", dtype=torch.float64)
    attention._apply_rotary_pos_emb = lambda q, k, cos, sin, unsqueeze_dim: (q, k)
    hidden = torch.randn(1, 4, 8, device="cuda", dtype=torch.float64)
    key = attention.k_proj(hidden).reshape(1, 4, 2, 2)
    value = attention.v_proj(hidden).reshape(1, 4, 2, 2)

    def reference(states, key, value, *, causal):
        query = attention.q_proj(states).reshape(1, -1, 4, 2).transpose(1, 2)
        key = key.transpose(1, 2).repeat_interleave(2, dim=1)
        value = value.transpose(1, 2).repeat_interleave(2, dim=1)
        scores = query @ key.transpose(-2, -1) * attention.scaling
        if causal:
            mask = torch.ones(scores.shape[-2:], device="cuda", dtype=torch.bool).triu(1)
            scores = scores.masked_fill(mask, -torch.inf)
        result = scores.softmax(-1) @ value
        return attention.o_proj(result.transpose(1, 2).reshape(1, -1, 8))

    actual = reasoner_attention(attention, hidden, None, None)
    expected = reference(hidden, key, value, causal=True)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    prefix_k, prefix_v = key[:, :3], value[:, :3]
    cache = SimpleNamespace(update=lambda layer_idx, k, v: (torch.cat([prefix_k, k], 1), torch.cat([prefix_v, v], 1)))
    decoded = reasoner_attention(attention, hidden[:, 3:], None, None, cache)
    torch.testing.assert_close(decoded, reference(hidden[:, 3:], key, value, causal=False), atol=1e-12, rtol=1e-12)


def test_inference_batches_rewritten_prompts_and_exports_generated_frames(tmp_path):
    image = tmp_path / "switch.jpg"
    Image.new("RGB", (16, 16), "blue").save(image)
    samples = [
        {
            "sample_id": f"{index:04d}",
            "source_prompt": f"Event {index}.",
            "benchmark_prompt": f"Benchmark {index}.",
            "image_path": image,
            "video_name": f"{index:04d}_generated_video.mp4",
        }
        for index in range(1, 4)
    ]
    rewrites, generated = [], []

    def rewrite(**values):
        rewrites.append(values)
        return {
            "raw_completion": '{"rewritten_event":"The blue block slides."}',
            "rewritten_prompt": "The blue block slides.",
        }

    def generate(prompts, images, seeds):
        generated.append((prompts, images, seeds))
        video = torch.ones(5, 3, 16, 16, device="cuda")
        video[0].zero_()
        return [video.clone() for _ in prompts]

    model = SimpleNamespace(
        reasoner=SimpleNamespace(rewrite=rewrite), reasoner_sampling=object(), generate_videos=generate
    )
    kwargs = {
        "output_dir": tmp_path / "run_01",
        "seed": 7,
        "generation": {"frames": 5, "fps": 24},
        "batch_size": 2,
        "resume": False,
    }
    infer_cases(model, samples, **kwargs)
    assert [len(batch[0]) for batch in generated] == [2, 1]
    assert all(prompt == "The blue block slides." for batch in generated for prompt in batch[0])
    assert [entry["source_prompt"] for entry in rewrites] == [sample["source_prompt"] for sample in samples]
    assert all(entry["duration_seconds"] == 1 / 6 and entry["seed"] == 7 for entry in rewrites)
    for sample in samples:
        with av.open(str(kwargs["output_dir"] / sample["video_name"])) as container:
            stream = container.streams.video[0]
            frames = list(container.decode(stream))
            assert len(frames) == 4 and stream.average_rate == 24
            assert frames[0].to_ndarray(format="rgb24").mean() > 240
        record = json.loads((kwargs["output_dir"] / "records" / f"{sample['sample_id']}.json").read_text())
        assert record["video"]["frame_count"] == 4
        assert record["video"]["duration_seconds"] == 1 / 6
        assert record["benchmark_prompt"] == sample["benchmark_prompt"]
        assert record["conditioning"] == "trained_reasoner_und_per_layer_kv"
    infer_cases(model, samples, **{**kwargs, "resume": True})
    assert len(rewrites) == 3 and len(generated) == 2


def test_runtime_uses_request_batch_output_contract_for_single_and_multiple_inputs():
    runtime = CosmosRuntime.__new__(CosmosRuntime)
    runtime.worker, runtime.od_config = SimpleNamespace(vllm_config=None), None
    runtime.module = torch.nn.Linear(1, 1, device="cuda")
    requests = []

    def request(prompt, image, seed):
        requests.append((prompt, image, seed))
        return SimpleNamespace(prompt=prompt, sampling_params=SimpleNamespace(seed=seed))

    def forward(batch):
        return [
            SimpleNamespace(output=torch.full((5, 3, 16, 16), index / 4, device="cuda"))
            for index in range(batch.num_reqs)
        ]

    runtime._request = request
    runtime.pipeline = SimpleNamespace(forward=forward)
    runtime.postprocess = lambda value, **kwargs: [value]
    for count in (1, 3):
        prompts = [f"Rewritten event {index}." for index in range(count)]
        images, seeds = [f"frame_{index}.jpg" for index in range(count)], list(range(count))
        videos = runtime.generate_videos(prompts, images, seeds)
        assert len(videos) == count
        for index, video in enumerate(videos):
            assert tuple(video.shape) == (5, 3, 16, 16)
            assert video.mean().item() == index / 4
        assert requests[-count:] == list(zip(prompts, images, seeds, strict=True))


def test_replica_decode_matches_native_tokens_and_finishes_locally(monkeypatch):
    from cosmos_framework.model.generator.mot.unified_mot import _impl_generate_reasoner_text

    class TextTower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity()])
            self.schedule = torch.tensor([[2, 3, 9], [5, 9, 9]], device="cuda")
            self.calls = 0

        def reasoner_forward(self, input_ids, *, cache, position_ids=None):
            step = 0 if cache.seq_len == 0 else cache.seq_len - 2
            key = input_ids.float().reshape(2, -1, 1, 1)
            cache.update(0, key, key)
            logits = torch.full((2, input_ids.shape[1], 12), -20.0, device="cuda")
            logits[:, -1].scatter_(1, self.schedule[:, step : step + 1], 20)
            self.calls += 1
            return logits

    model = SimpleNamespace(model=TextTower(), lm_head=torch.nn.Identity())
    inputs = torch.tensor([[1, 7, 8], [4, 6, 8]], device="cuda")
    arguments = {
        "input_ids": inputs,
        "max_new_tokens": 8,
        "eos_token_id": 9,
        "pad_token_id": 0,
        "do_sample": True,
        "temperature": 0.7,
        "top_k": 4,
        "top_p": 0.9,
        "repetition_penalty": 1.1,
        "presence_penalty": 0.5,
        "seed": 42,
        "return_only_new_tokens": True,
    }
    reference = _impl_generate_reasoner_text(model, **arguments)

    def cross_rank_reduce(*args, **kwargs):
        raise AssertionError("A complete reasoner replica finishes its own decode batch")

    monkeypatch.setattr(torch.distributed, "all_reduce", cross_rank_reduce)
    model.model.calls = 0
    actual = generate_replica_text(model, **arguments)
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    torch.testing.assert_close(actual, inputs.new_tensor([[2, 3, 9], [5, 9, 0]]), atol=0, rtol=0)
    assert model.model.calls == 3
