"""Console entry point. All paths are relative to the current directory."""

import argparse
import json
from pathlib import Path

from .model import Codec, compact, fit


def main():
    parser = argparse.ArgumentParser(prog="polybyte")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("fetch", help="download and verify UD files")
    commands.add_parser("benchmark", help="train on UD, select on dev, score on test")
    commands.add_parser("report", help="recompute the report from paired counts")
    train = commands.add_parser("train", help="train from UTF-8, one document per line")
    train.add_argument("corpus", type=Path)
    train.add_argument("output", type=Path)
    train.add_argument("--size", type=int, default=8192)
    train.add_argument(
        "--kind", choices=["bpe", "marked", "wordpiece", "polybyte"], default="polybyte"
    )
    encode = commands.add_parser("encode")
    encode.add_argument("model")
    encode.add_argument("text")
    decode = commands.add_parser("decode")
    decode.add_argument("model")
    decode.add_argument("ids", type=int, nargs="*")
    args = parser.parse_args()
    if args.command == "fetch":
        from .data import download

        download()
    elif args.command == "benchmark":
        from .benchmark import evaluate
        from .benchmark import train as select

        select()
        evaluate()
    elif args.command == "report":
        from .report import summarize

        summarize()
    elif args.command == "train":
        rows = args.corpus.read_text(encoding="utf8").splitlines()
        if args.kind == "polybyte":
            model = compact(fit(rows, 2 * args.size, "marked"), rows, args.size)
        else:
            model = fit(rows, args.size, args.kind)
        model.save(args.output)
    elif args.command == "encode":
        print(json.dumps(Codec.load(args.model).encode(args.text)))
    else:
        print(Codec.load(args.model).decode(args.ids))


if __name__ == "__main__":
    main()
