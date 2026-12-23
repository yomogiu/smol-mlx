# smol-mlx roadmap

**Next milestone — demonstrate a reproducible comparison on Apple silicon.** Start on the MacBook Pro. Repeat on the 32 GB Mac mini before recommending settings for that machine. A measured slowdown is a useful result.

## Already implemented

- [x] Local streaming chat with image input, model selection, native MLX-VLM LoRA loading and model unload.
- [x] Stock MLX-VLM, an opt-in fused Metal SwiGLU kernel and a separate DSpark generation mode.
- [x] Kernel and generation comparisons with warmups, alternating trials, SQLite history and JSON export. Generation speedup is withheld if token IDs differ.
- [x] Offline tests with a tiny randomly initialized Inkling 2 loop model, including image input and adapter removal.

Linux CPU tests cover the app and numerical checks. Pretrained Mini quality, memory use and Metal performance still need measurements.

## P0 — Validate on a Mac

Work through the [setup guide](README.md#start-on-apple-silicon) and keep raw results local. Unload the model in the app before running a separate CLI generation benchmark.

- [ ] **Check Metal without weights.** Run `HF_HUB_OFFLINE=1 uv run --locked pytest -q -rs`. Confirm `test_metal_generation` runs and passes. Run `uv run smol bench --rows 8` and `--rows 1024`. Confirm both results compare MLX-VLM with Fused Metal.
- [ ] **Install the native Mini checkpoint.** Check available disk and unified memory first. Run `HF_HOME="$PWD/.smol/hf" uv run smol setup --model mini` on the inference host. Verify the complete snapshot, including `hf_quant_config.json`, then load it offline. The download is about 20 GB. Keep the native NVFP4/MXFP8 mix as the first baseline.
- [ ] **Establish stock behavior.** Start with reasoning off, no adapter and 128 output tokens. Test a follow-up, one image, cancellation, unload and reload. Record the chip, memory, macOS, checkpoint revision, time to first token, prefill and decode rates, peak MLX memory and system memory pressure.
- [ ] **Measure end-to-end latency.** Run `uv run smol bench --candidate metal --max-tokens 128` on short and long prompts. Repeat with `--candidate dspark` separately. Export the results from Experiments. Check token agreement, trial spread and memory before claiming a win. Report kernel and generation results separately.
- [ ] **Verify a real LoRA.** Use a trusted Mini-compatible adapter and a fixed prompt. Check that the adapter changes its target behavior and that switching back to No LoRA restores the stock output.

## P1 — Make experiments easier to reproduce

- [ ] **Harden setup** in [runtime.py](smol_mlx/runtime.py). Check every indexed shard and required tokenizer file before marking weights ready. Test interrupted downloads, missing shards, stale symlinks and offline reuse. Show a recovery command in the UI.
- [ ] **Add a stock-only benchmark** in [cli.py](smol_mlx/cli.py) and [experiments.py](smol_mlx/experiments.py). Save a standalone baseline without loading the drafter. Label whether the drafter is resident during comparisons so its memory cost is clear.
- [ ] **Make runs repeatable.** Add named, public test prompts for short chat, long prefill and code. Record the prompt ID, model and adapter revisions, quantization, OS, memory and uncommitted code changes. Keep private prompt text out of exports.
- [ ] **Improve Compare and Experiments.** Show prefill throughput, sample spread and the first mismatched token position. Allow reruns of named generation workloads and comparison of saved runs with compatible settings.
- [ ] **Test the UI and API.** Automate streaming, cancellation, adapter changes, comparison and export. Fix the inference API default of 11 repeats, which exceeds its limit of five, and test requests that omit the count. Run offline tests and lint in CI.

## P2 — Optimize from profiles

- [ ] **Profile prefill and decode independently.** Capture actual tensor shapes and invocation counts for SwiGLU, expert routing, grouped projections and short convolutions. Pick the next kernel by time spent in the operation.
- [ ] **Compare memory options.** Test an 8-bit KV cache against the default at increasing context lengths while holding the native weights fixed. Track output quality, memory pressure, failures and latency. Evaluate alternative weight quantizations separately if memory remains a bottleneck.
- [ ] **Make kernel experiments pluggable.** Register each candidate with its reference, supported shapes and dtypes, correctness tests and fallback. Show the source diff and preserve unsuccessful trials. Keep stock as the default.
- [ ] **Run benchmarks on the Mac mini from the MacBook.** Verify the [SSH tunnel](README.md#start-on-apple-silicon) first. Then add a runner for named workloads that returns JSON and records the tested revision. Keep the inference server on loopback.

Follow [AGENTS.md](AGENTS.md) for the optimization workflow. When closing a task, link the test, commit or sanitized measurement that verifies it.
