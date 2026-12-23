# smol-mlx

Chat with Inkling 2 Mini and compare kernel changes on the same machine. The web UI ships with the Python package. It needs no Node build, hosted inference key or external UI assets.

See [TODO.md](TODO.md) for the Mac validation checklist and the next optimization experiments.

## Start on Apple silicon

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and open Terminal in the extracted project folder. Use a native arm64 shell on a recent macOS version supported by MLX 0.33.

```sh
uv sync --locked --python 3.12
uv run smol setup
uv run smol serve
```

Open `http://127.0.0.1:3000` in a browser. Setup explicitly downloads [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) to the Hugging Face cache and links it at `.smol/models/mini`. The native checkpoint is about 20 GB including the drafter. Keep the snapshot intact, including hf_quant_config.json. The first message loads the model. For a smaller download, use `uv run smol setup --model qwen` and choose Qwen2 VL in Chat. For existing trusted weights, place the complete snapshot at the corresponding model path or symlink it there before starting the server.

On a 32 GB Mac, close memory-heavy apps and try a short prompt with Stock MLX, reasoning off and a 128-token limit. Watch Activity Monitor for memory pressure. The 8K estimated context guard, one-image limit and 128-token prefill chunks are conservative defaults. Actual memory depends on inputs and system load. DSpark uses additional memory and its drafter stays resident until unload. Use Controls → Unload model to reclaim memory. An image may be JPEG, PNG or WebP, up to 4 MB and 16 megapixels. Images are scaled down to fit 896 × 896.

To use the MacBook as a client with inference on the mini, start the server on the mini, then use SSH port forwarding from the MacBook if Remote Login is enabled. Replace the account and host in this example with your own.

```sh
ssh -N -L 3000:127.0.0.1:3000 username@mac-mini.local
```

Open the same loopback address on the MacBook. The local API has no authentication. Keep it bound to loopback.

## Adapters and privacy

Put each trusted native MLX-VLM LoRA in its own folder as shown below.

```text
.smol/adapters/mini/my-adapter/adapter_config.json
.smol/adapters/mini/my-adapter/adapters.safetensors
```

Use the matching base model. The loader accepts MLX-VLM lora_parameters and matching lora_a/lora_b tensors in adapters.safetensors or weights.safetensors. It rejects mismatched keys and shapes. Generic Hugging Face PEFT and Tinker formats may require conversion. Refresh the page, select the adapter under Controls and send a message. Switching adapters or selecting No LoRA reloads a clean base on next use. Unload before replacing files under the same adapter name.

Text chats are saved in browser local storage (up to 20). Image chats stay in memory. The trash button clears browser history. Experiment records include a hash of the prompt, settings and measurements. They are saved to .smol/runs.sqlite3. The UI shows the last 100 runs. Set SMOL_HOME to use a different data directory for models, adapters and runs.

## Run an experiment

Start with a kernel comparison, which requires no model downloads. On x86-64 Linux it compares eager MLX with MLX-VLM on CPU. On Apple silicon it compares the upstream compiled activation against the experimental Metal kernel. The default 8 × 2304 shape is a synthetic workload. Adjust rows and width for a profiled tensor. CPU numbers do not predict Metal speedups.

```sh
uv run smol bench --rows 8
uv run smol bench --rows 1024
```

The runner checks finite outputs and numerical agreement, warms each variant three times, alternates execution order and reports median synchronized wall time across 11 samples. Metal also checks irregular shapes in FP32, FP16 and BF16 before use. The source is in smol_mlx/kernels.py. Restart the server after code changes. Stock remains the default.

Use Compare → Generation or the CLI with Mini weights to measure end-to-end impact. Stop the app or unload its model first if using a separate CLI process on a memory-constrained machine.

```sh
uv run smol bench --candidate metal --max-tokens 128
uv run smol bench --candidate dspark --max-tokens 128
```

Each generation comparison uses the same input and greedy decoding, one warmup per path and three alternating timed trials. Generation timing includes input processing by the generator and excludes checkpoint loading, chat templating and network transfer. Speedup is median stock latency divided by median candidate latency. A value under 1 means the candidate was slower. The ratio is withheld if any generated token sequences differ. Check raw samples, time to first token, peak MLX memory and throughput in Experiments. Peak memory includes resident model allocations. Use several prompts and repeat on an idle machine before drawing conclusions. DSpark and fused Metal are separate experiments.

## Development

```sh
uv sync --locked --python 3.12
HF_HUB_OFFLINE=1 uv run pytest -q
uv run ruff check .
uv run smol serve
```

Tests create a tiny random Inkling 2 loop checkpoint with a synthetic tokenizer, image and adapter. They exercise local inference. Assess pretrained quality separately. The Metal generation test runs on Apple silicon. The [upstream MLX-VLM Inkling guide](https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/models/inkling2/README.md) documents checkpoint formats and limitations.
