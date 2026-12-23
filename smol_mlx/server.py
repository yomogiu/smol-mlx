import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, closing
from pathlib import Path
from threading import Event
from typing import Literal

import mlx.core as mx
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import experiments, kernels, runtime


def cleanup():
    engine.unload()
    mx.clear_streams()


@asynccontextmanager
async def lifespan(app):
    # Keep model loads, generation and stream cleanup on one thread.
    with ThreadPoolExecutor(max_workers=1) as worker:
        app.state.worker = worker
        try:
            yield
        finally:
            await asyncio.wrap_future(app.state.worker.submit(cleanup))


app = FastAPI(lifespan=lifespan)
engine = runtime.Engine()


class Benchmark(BaseModel):
    kind: Literal["kernel", "inference"] = "kernel"
    rows: int = Field(default=8, ge=1, le=2048)
    width: int = Field(default=2304, ge=16, le=8192)
    repeats: int = Field(default=11, ge=1, le=101)
    request: runtime.Request | None = None


@app.get("/api/status")
def status():
    return dict(
        device=experiments.device(),
        metal=kernels.METAL,
        mlx=mx.__version__,
        source=kernels.SOURCE,
        models={
            name: dict(
                repo=repo, ready=runtime.ready(name), adapters=runtime.adapters(name)
            )
            for name, repo in runtime.MODELS.items()
        },
    )


@app.get("/api/runs")
def runs():
    return experiments.history()


@app.post("/api/bench")
async def bench(config: Benchmark):
    def run():
        if config.kind == "kernel":
            result = kernels.bench_kernel(config.rows, config.width, config.repeats)
        else:
            if config.request is None or config.repeats > 5:
                raise ValueError("Specify a prompt and at most five inference repeats.")
            result = experiments.compare(engine, config.request, config.repeats)
        return experiments.save(result)

    try:
        return await asyncio.wrap_future(app.state.worker.submit(run))
    except Exception as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/unload")
async def unload():
    await asyncio.wrap_future(app.state.worker.submit(engine.unload))
    return {"unloaded": True}


@app.post("/api/chat")
async def chat(req: runtime.Request):
    async def stream():
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        stopped = Event()

        def send(item):
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def produce():
            try:
                if stopped.is_set():
                    return
                with closing(engine.generate(req)) as events:
                    for event in events:
                        if stopped.is_set():
                            break
                        event.pop("ids", None)
                        send(json.dumps(event, allow_nan=False) + "\n")
            except Exception as exc:
                send(json.dumps({"error": str(exc)}) + "\n")
            finally:
                send(None)

        task = app.state.worker.submit(produce)
        try:
            while (item := await queue.get()) is not None:
                yield item
        finally:
            stopped.set()
            task.cancel()

    return StreamingResponse(
        stream(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store"},
    )


app.mount("/", StaticFiles(directory=Path(__file__).with_name("web"), html=True))
