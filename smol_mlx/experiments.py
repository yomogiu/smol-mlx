import hashlib
import json
import platform
import sqlite3
import subprocess
from contextlib import closing
from datetime import datetime, timezone
from importlib.metadata import version
from statistics import median
from uuid import uuid4

import mlx.core as mx

from . import kernels, runtime


def device():
    return (
        mx.device_info().get("device_name", "Apple GPU")
        if kernels.METAL
        else f"{platform.machine()} CPU"
    )


def database():
    runtime.ROOT.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(runtime.ROOT / "runs.sqlite3")
    db.execute("CREATE TABLE IF NOT EXISTS runs (data TEXT NOT NULL)")
    return db


def history():
    with closing(database()) as db:
        return [
            json.loads(row[0])
            for row in db.execute("SELECT data FROM runs ORDER BY rowid DESC LIMIT 100")
        ]


def save(result):
    git = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"], capture_output=True, text=True
    )
    result.update(
        id=uuid4().hex,
        created=datetime.now(timezone.utc).isoformat(),
        device=device(),
        mlx=mx.__version__,
        vlm=version("mlx-vlm"),
        commit=git.stdout.strip() or None,
        kernel_sha=hashlib.sha256(kernels.SOURCE.encode()).hexdigest()
        if kernels.METAL
        else None,
    )
    with closing(database()) as db, db:
        db.execute(
            "INSERT INTO runs VALUES (?)", (json.dumps(result, allow_nan=False),)
        )
    return result


def compare(engine, req, repeats=3):
    if req.mode == "stock" or req.model != "mini":
        raise ValueError("Choose a Mini candidate to compare with stock.")
    modes = {
        "Stock": req.model_copy(update={"mode": "stock"}),
        ("Fused Metal" if req.mode == "metal" else "DSpark"): req,
    }
    results = {name: [] for name in modes}
    baseline = None
    matched = True
    for i in range(repeats + 1):
        for name in list(modes)[:: (-1 if i % 2 else 1)]:
            for event in engine.generate(modes[name]):
                if "metrics" in event:
                    if i:
                        results[name].append(event["metrics"])
                    if baseline is None:
                        baseline = event["ids"]
                    matched &= bool(baseline) and event["ids"] == baseline
    samples = {
        key: [m["seconds"] * 1000 for m in values] for key, values in results.items()
    }
    a, b = map(median, samples.values())
    return dict(
        kind="inference",
        title="Inkling 2 Mini",
        unit="ms",
        samples=samples,
        metrics=results,
        matched=matched,
        speedup=a / b if matched else None,
        settings=req.model_dump(exclude={"messages"}),
        checkpoint=runtime.directory(req.model).resolve().name,
        prompt_sha=hashlib.sha256(
            req.model_dump_json(include={"messages"}).encode()
        ).hexdigest(),
    )
