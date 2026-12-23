import argparse
import json

from . import experiments, kernels, runtime


def main():
    parser = argparse.ArgumentParser(prog="smol")
    cmds = parser.add_subparsers(dest="command", required=True)
    setup = cmds.add_parser(
        "setup", help="Download one model to the Hugging Face cache"
    )
    setup.add_argument("--model", choices=runtime.MODELS, default="mini")
    serve = cmds.add_parser("serve")
    serve.add_argument("--port", type=int, default=3000)
    bench = cmds.add_parser("bench")
    bench.add_argument(
        "--rows", type=int, choices=range(1, 2049), metavar="1..2048", default=8
    )
    bench.add_argument(
        "--candidate", choices=["kernel", "metal", "dspark"], default="kernel"
    )
    bench.add_argument("--prompt", default="Explain how a GPU works in two sentences.")
    bench.add_argument("--adapter", default="")
    bench.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args()
    if args.command == "setup":
        print(runtime.setup(args.model))
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("smol_mlx.server:app", host="127.0.0.1", port=args.port)
    else:
        if args.candidate == "kernel":
            result = kernels.bench_kernel(rows=args.rows)
        else:
            req = runtime.Request(
                messages=[{"role": "user", "content": args.prompt}],
                mode=args.candidate,
                adapter=args.adapter,
                max_tokens=args.max_tokens,
            )
            result = experiments.compare(runtime.Engine(), req)
        print(json.dumps(experiments.save(result), indent=2))
