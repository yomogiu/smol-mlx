# Working on smol-mlx

Use this checkout directly. Cloud tasks are isolated. Only create a Git worktree on explicit request. Run commands from the repository root with uv and Python 3.12. Keep .smol, checkpoints, adapters, caches, credentials and user prompts out of Git.

## Optimizing a kernel

1. Record the device, model revision, adapter, data type, tensor shape and workload. Profile representative prefill and decode paths separately. Verify the target operation actually executes.
2. Keep the stock MLX-VLM path available and the default. Implement opt-in changes in smol_mlx/kernels.py. The existing fused activation is scoped to the model during generation. Keep restoration in a finally block.
3. Test numerical agreement against the pinned upstream implementation, including non-aligned shapes, low precision, edge values and invalid inputs. Run `HF_HUB_OFFLINE=1 uv run pytest -q` and `uv run ruff check .`.
4. On Apple silicon run `uv run smol bench` at several shapes. With Mini installed run `uv run smol bench --candidate metal` with representative prompts. Record raw samples and slowdowns. Use an idle host and one model process. Restart the server after edits.
5. Report measured changes with hardware, trial counts, output agreement and memory. Separate kernel timings from generation latency. Linux CPU tests cannot establish Metal correctness or speed. If Metal is unavailable, state which tests remain unrun. Leave unsuccessful candidates disabled.

The UI lives in smol_mlx/web and ships directly with the Python wheel. Check the chat flow and Compare → Experiments after changing it. The server is local-only. Avoid initiating large model downloads as part of routine tests.
