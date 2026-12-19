"""Download test sources and select unique training rows without test overlap."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

from .external import digest
from .wiki import LANGS, ROOT

NEWS = "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/468c6b69c7f6a75d31d4743d9daba2af566cc18d/NTREX-128/newstest2019-"
XL = "https://huggingface.co/datasets/csebuetnlp/xlsum/resolve/ab04842511fc357feae53281fd104aa3c36dff07/"
NT_CODES = ["eng", "hin", "arb", "zho-CN", "spa", "jpn", "ben", "mar", "tam", "tel"]
XL_CODES = [
    "english",
    "hindi",
    "arabic",
    "chinese_simplified",
    "spanish",
    "japanese",
    "bengali",
    "marathi",
    "tamil",
    "telugu",
]


def files():
    urls = {}
    for key, n, x in zip(LANGS, NT_CODES, XL_CODES, strict=True):
        urls["nt-" + key] = NEWS + ("src." if key == "en" else "ref.") + n + ".txt"
        urls["xl-" + key] = XL + x + "/test/0000.parquet"
    return urls


def fetch(item):
    name, url = item
    path = ROOT / name
    if path.exists():
        return
    for i in range(4):
        try:
            with urlopen(url, timeout=150) as stream:
                raw = stream.read()
            if name.startswith("xl") and not raw.endswith(b"PAR1"):
                raise ValueError(name)
            path.write_bytes(raw)
            print(name, len(raw), flush=True)
            return
        except OSError as exc:
            print(name, str(exc), flush=True)
            if i == 3:
                raise
            time.sleep(3**i)


def fingerprint(text):
    import hashlib

    return hashlib.sha256(" ".join(text.split()).encode()).digest()


def prepare():
    import random
    from pathlib import Path

    import pyarrow.parquet as pq

    from .data import read_split
    from .external import ROOT as PREV
    from .heldout import load

    out = Path("scale")
    out.mkdir(exist_ok=True)
    old = set()
    for split in ("train", "dev", "test"):
        read_split(split, old)
    for name in json.loads(Path("external.json").read_text()):
        old.update((PREV / name).read_text(encoding="utf8").splitlines())
    for dataset in load().values():
        for rows in dataset.values():
            old.update(rows)
    seen = {fingerprint(s) for s in old}
    del old
    news = [
        (ROOT / ("nt-" + key)).read_text(encoding="utf-8-sig").splitlines()
        for key in LANGS
    ]
    aligned = []
    for row in zip(*news, strict=True):
        if all(text.strip() and fingerprint(text) not in seen for text in row):
            aligned.append(row)
            seen.update(map(fingerprint, row))
    test = {"ntrex": dict(zip(LANGS, zip(*aligned), strict=True)), "xlsum": {}}
    for key in LANGS:
        summaries = (
            pq.ParquetFile(ROOT / ("xl-" + key))
            .read(columns=["summary"])
            .column(0)
            .to_pylist()
        )
        random.Random(1729).shuffle(summaries)
        rows = []
        for text in summaries:
            if text and text.strip() and fingerprint(text) not in seen:
                rows.append(text)
                seen.add(fingerprint(text))
                if len(rows) == 800:
                    break
        if len(rows) != 800:
            raise ValueError((key, len(rows)))
        test["xlsum"][key] = rows
    testpath = ROOT / "test.json"
    testpath.write_bytes(json.dumps(test, ensure_ascii=False).encode())
    train = ROOT / "train.txt"
    with train.open("wb") as f:
        for key in LANGS:
            count = 0
            for text in (ROOT / (key + ".txt")).read_text(encoding="utf8").splitlines():
                token = fingerprint(text)
                if token not in seen:
                    f.write((text + "\n").encode())
                    seen.add(token)
                    count += 1
                    if count == 100000:
                        break
            if count != 100000:
                raise ValueError((key, count))
    data = {
        "train": digest(train),
        "test": digest(testpath),
        "per_language": 100000,
        "test_rows": {k: len(v["en"]) for k, v in test.items()},
        "sources": {
            name: {"url": url, "sha256": digest(ROOT / name)}
            for name, url in files().items()
        },
        "wiki_prefix": {k: digest(ROOT / (k + ".txt")) for k in LANGS},
    }
    lock = out / "data.json"
    if lock.exists() and json.loads(lock.read_text()) != data:
        raise ValueError("Corpus manifest changed")
    lock.write_text(json.dumps(data, indent=2) + "\n")
    print("Ready", data["test_rows"], flush=True)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, files().items()))
    prepare()
