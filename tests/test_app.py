import json

import mlx.core as mx
import pytest
from fastapi.testclient import TestClient

from smol_mlx import experiments, kernels, runtime, server


@pytest.fixture(autouse=True)
def local(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    monkeypatch.setattr(server, "engine", runtime.Engine())
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


@pytest.fixture
def mini():
    """Build a miniature random Inkling 2 loop checkpoint. No pretrained weights."""
    from mlx_vlm.models.inkling2 import Model, ModelConfig
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    mx.random.seed(13)
    cfg = dict(
        model_type="inkling2_loop",
        image_token_id=62,
        eos_token_id=63,
        text_config=dict(
            model_type="inkling2_loop_text",
            hidden_size=32,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=1,
            swa_num_attention_heads=2,
            swa_num_key_value_heads=1,
            swa_head_dim=16,
            head_dim=16,
            vocab_size=64,
            unpadded_vocab_size=64,
            intermediate_size=32,
            d_rel=4,
            rel_extent=8,
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_layers_per_attn_res_block=1,
            loop_config=dict(core_start=1, core_end=2, num_passes=2, gate_rank=4),
        ),
        vision_config=dict(
            text_hidden_size=32,
            out_hidden_size=32,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            projection_hidden_dim=32,
        ),
    )
    path = runtime.directory("mini")
    path.mkdir(parents=True)
    model = Model(ModelConfig(**cfg))
    model.save_weights(str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(cfg))
    (path / "hf_quant_config.json").write_text("{}")
    vocab = {f"word{i}": i for i in range(62)}
    vocab.update({"<image>": 62, "<eos>": 63})
    tok = Tokenizer(models.WordLevel(vocab, unk_token="word0"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token="<eos>",
        pad_token="<eos>",
        additional_special_tokens=["<image>"],
    )
    tokenizer.chat_template = "{% for m in messages %}{{ m.role }} {% for c in m.content %}{% if c.type == 'image' %}<image>{% else %}{{ c.text }}{% endif %}{% endfor %} {% endfor %}"
    tokenizer.save_pretrained(path)
    (path / "processor_config.json").write_text(json.dumps({"image_token": "<image>"}))
    return path


PROMPT = {"messages": [{"role": "user", "content": "word1 word2"}], "max_tokens": 4}


def test_chat(mini):
    with TestClient(server.app) as client:
        r = client.post("/api/chat", json=PROMPT)
        events = [json.loads(line) for line in r.iter_lines()]
        assert "error" not in events[-1], events
        assert events[-1]["metrics"]["tokens"] > 0
        assert len(events) > 1
        assert client.post("/api/unload").json()["unloaded"]
        assert server.engine.model is None


def test_lora(mini):
    base = "language_model.model.layers.0.self_attn.q_proj"
    path = runtime.ROOT / "adapters" / "mini" / "one"
    path.mkdir(parents=True)
    (path / "adapter_config.json").write_text(
        json.dumps({"lora_parameters": dict(rank=2, scale=1, dropout=0, keys=[base])})
    )
    mx.save_safetensors(
        str(path / "adapters.safetensors"),
        {base + ".lora_a": mx.ones((32, 2)), base + ".lora_b": mx.ones((2, 32))},
    )
    assert runtime.adapters("mini") == ["one"]
    engine = runtime.Engine()
    req = runtime.Request(**PROMPT, adapter="one")
    engine.load(req)
    layer = engine.model.layers[0].self_attn.q_proj
    x = mx.ones((1, 32))
    assert mx.allclose(layer(x) - layer.linear(x), mx.full((1, 32), 64.0)).item()
    engine.load(runtime.Request(**PROMPT))
    assert not hasattr(engine.model.layers[0].self_attn.q_proj, "lora_a")
    mx.save_safetensors(
        str(path / "adapters.safetensors"),
        {base + ".lora_a": mx.ones((1, 2)), base + ".lora_b": mx.ones((2, 32))},
    )
    with pytest.raises(ValueError, match="tensors do not match"):
        engine.load(req)


def test_benchmark_api():
    with TestClient(server.app) as client:
        assert client.get("/").status_code == 200
        assert not client.get("/api/status").json()["models"]["mini"]["ready"]
        assert client.get("/api/runs").json() == []
        assert client.post("/api/bench", json={"rows": 0}).status_code == 422
        r = client.post("/api/bench", json={"rows": 3, "width": 171, "repeats": 3})
        assert r.status_code == 200, r.text
        result = r.json()
        assert result["speedup"] > 0
        assert all(
            len(samples) == 3 and min(samples) > 0
            for samples in result["samples"].values()
        )
        assert client.get("/api/runs").json() == [result]


def test_missing_and_invalid():
    with TestClient(server.app) as client:
        r = client.post("/api/chat", json=PROMPT)
        assert "smol setup" in r.json()["error"]
        assert (
            "Unknown adapter"
            in client.post("/api/chat", json={**PROMPT, "adapter": "../etc"}).json()[
                "error"
            ]
        )
        assert (
            client.post(
                "/api/chat", json={**PROMPT, "model": "qwen", "mode": "dspark"}
            ).status_code
            == 422
        )


def test_check_detects_incorrect_output():
    with pytest.raises(AssertionError):
        kernels.check(
            (*kernels.inputs(2, 16, mx.float32), 4.0, 25.0),
            {"ref": kernels.eager, "test": lambda x, *rest: x},
        )


def test_measurements():
    class Engine:
        count = 0

        def generate(self, req):
            self.count += 1
            yield {
                "metrics": {"seconds": 1 if req.mode == "stock" else 0.5},
                "ids": [int(self.count > 6)],
            }

    req = runtime.Request(**PROMPT, mode="dspark")
    engine = Engine()
    a = experiments.compare(engine, req, 2)
    assert a["speedup"] == 2 and engine.count == 6 and a["matched"]
    engine.count = 4
    b = experiments.compare(engine, req, 2)
    assert b["speedup"] is None and not b["matched"]
    assert "word1" not in json.dumps(b)


def test_activation_restores_on_error(mini, monkeypatch):
    engine = runtime.Engine()
    engine.load(runtime.Request(**PROMPT))
    blocks = [layer.mlp.switch_mlp for layer in engine.model.layers]
    original = [b.activation for b in blocks]
    monkeypatch.setattr(kernels, "validate_metal", lambda *args: None)
    monkeypatch.setattr(kernels, "fused", kernels.eager)
    with pytest.raises(InterruptedError), kernels.activation(engine.model, True):
        for b, act in zip(blocks, original):
            assert b.activation is not act
            pair = kernels.inputs(4, 32, mx.float32)
            assert mx.allclose(b.activation(*pair), act(*pair)).item()
        raise InterruptedError
    assert all(b.activation is act for b, act in zip(blocks, original))


@pytest.mark.skipif(not kernels.METAL, reason="Apple silicon required")
def test_metal_generation(mini):
    engine = runtime.Engine()
    result = experiments.compare(engine, runtime.Request(**PROMPT, mode="metal"), 1)
    assert result["matched"]


def test_image(mini):
    import base64
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (80, 80), (32, 120, 32)).save(buf, "PNG")
    req = runtime.Request(
        messages=[
            {
                "role": "user",
                "content": "word2",
                "image": base64.b64encode(buf.getvalue()).decode(),
            }
        ],
        max_tokens=3,
    )
    events = list(runtime.Engine().generate(req))
    assert events[-1]["metrics"]["tokens"] > 0


def test_setup_from_cache(mini, monkeypatch, tmp_path):
    import huggingface_hub

    monkeypatch.setattr(runtime, "ROOT", tmp_path / "alternate")
    calls = []

    def cached(repo):
        calls.append(repo)
        return str(mini)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", cached)
    assert runtime.setup("mini").resolve() == mini
    assert runtime.setup("mini").resolve() == mini
    assert calls == [runtime.MODELS["mini"]]
