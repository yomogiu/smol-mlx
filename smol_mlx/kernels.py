"""Inkling 2's soft-capped SwiGLU. Keep upstream as the Metal baseline."""

from contextlib import contextmanager
from functools import cache
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import numpy as np

METAL = mx.metal.is_available()
SOURCE = """uint i = thread_position_in_grid.x;
float g = float(gate[i]);
float u = float(up[i]);
float gc = caps[0], uc = caps[1];
float activation = tanh(g / gc) * gc;
float scale = 1.0f / (1.0f + exp(-g));
out[i] = T(activation * scale * tanh(u / uc) * uc);"""


def eager(up, gate, gc, uc):
    g, u = gate.astype(mx.float32), up.astype(mx.float32)
    return (mx.tanh(g / gc) * gc * mx.sigmoid(g) * mx.tanh(u / uc) * uc).astype(
        gate.dtype
    )


@cache
def shader():
    if not METAL:
        raise ValueError("The custom kernel requires Metal on Apple silicon.")
    return mx.fast.metal_kernel(
        name="smol_softcap",
        input_names=["up", "gate", "caps"],
        output_names=["out"],
        source=SOURCE,
    )


@cache
def caps(gc, uc):
    return mx.array([gc, uc], dtype=mx.float32)


def fused(up, gate, gc, uc):
    if up.shape != gate.shape or up.dtype != gate.dtype:
        raise ValueError("SwiGLU inputs must have matching shapes and dtypes.")
    return shader()(
        inputs=[up, gate, caps(gc, uc)],
        template=[("T", gate.dtype)],
        grid=(gate.size, 1, 1),
        threadgroup=(min(256, gate.size), 1, 1),
        output_shapes=[gate.shape],
        output_dtypes=[gate.dtype],
    )[0]


def implementations():
    from mlx_vlm.models.inkling2.language import _softcapped_swiglu

    if METAL:
        return {"MLX-VLM": _softcapped_swiglu, "Fused Metal": fused}
    return {"MLX eager": eager, "MLX-VLM": _softcapped_swiglu}


def inputs(rows, width, dtype):
    gen = np.random.default_rng(42)
    x = gen.normal(0, 6, (2, rows, width)).astype("float32")
    x[:, 0, :5] = [-100, -1, 0, 1, 100]
    return tuple(mx.array(t, dtype=dtype) for t in x)


def check(args, functions):
    ref, test = [f(*args).astype(mx.float32) for f in functions.values()]
    mx.eval(ref, test)
    tolerance = {mx.bfloat16: 0.009, mx.float16: 0.0011, mx.float32: 1e-5}[
        args[0].dtype
    ]
    np.testing.assert_allclose(
        np.asarray(test),
        np.asarray(ref),
        rtol=tolerance,
        atol=tolerance,
        equal_nan=False,
    )
    if not mx.all(mx.isfinite(test)).item():
        raise ValueError("Nonfinite activation.")
    return mx.max(mx.abs(test - ref)).item()


@cache
def validate_metal(gc, uc):
    if not METAL:
        raise ValueError("Requires Apple silicon.")
    for dtype in (mx.float32, mx.float16, mx.bfloat16):
        check((*inputs(7, 257, dtype), gc, uc), implementations())


@contextmanager
def activation(model, enabled):
    """Replace just this model's expert activations, restoring even on cancellation."""
    original = []
    try:
        if enabled:
            for layer in model.layers:
                block = layer.mlp.switch_mlp
                act = block.activation
                gc, uc = act.gate_cap, act.up_cap
                validate_metal(gc, uc)
                original.append((block, act))
                block.activation = lambda up, gate, g=gc, u=uc: fused(up, gate, g, u)
            if not original:
                raise ValueError("No Inkling expert layers found.")
        yield
    finally:
        for block, act in original:
            block.activation = act


def bench_kernel(rows=8, width=2304, repeats=11):
    functions = implementations()
    dtype = mx.bfloat16 if METAL else mx.float32
    args = (*inputs(rows, width, dtype), 4.0, 25.0)
    if METAL:
        validate_metal(4.0, 25.0)
    error = check(args, functions)
    samples = {name: [] for name in functions}
    for i in range(repeats + 3):
        for name in list(functions)[:: (-1 if i % 2 else 1)]:
            mx.synchronize()
            start = perf_counter_ns()
            mx.eval(functions[name](*args))
            mx.synchronize()
            if i >= 3:
                samples[name].append((perf_counter_ns() - start) / 1000)
    a, b = map(median, samples.values())
    return dict(
        kind="kernel",
        title="Soft-capped SwiGLU",
        shape=[rows, width],
        dtype=str(dtype).split(".")[-1],
        max_error=error,
        unit="µs",
        samples=samples,
        speedup=a / b,
        source=SOURCE if METAL else None,
    )
