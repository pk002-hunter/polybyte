"""Download locked evaluation sources and align by source ID, never by row order."""

import json
import tarfile
from pathlib import Path
from urllib.request import urlopen

from .data import read_split
from .external import CODES, ROOT, digest

BELE = "https://huggingface.co/datasets/facebook/belebele/resolve/c8e56b6fb6e58e7000e648ffb8828375ac7c059b/data/"
MASS = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
DIR = Path("data/factorial")
LOCK = Path("factorial-sources.json")
LOCALES = {
    "en_ewt": "en-US",
    "hi_hdtb": "hi-IN",
    "ar_padt": "ar-SA",
    "zh_gsd": "zh-CN",
    "es_ancora": "es-ES",
    "ja_gsd": "ja-JP",
}


def fetch():
    DIR.mkdir(parents=True, exist_ok=True)
    urls = {"massive.tar.gz": MASS}
    for code, _ in CODES.values():
        urls["v2-" + code + ".jsonl"] = BELE + code + ".jsonl"
    manifest = {}
    for name, url in urls.items():
        path = DIR / name
        if not path.exists():
            with urlopen(url, timeout=180) as stream:
                data = stream.read()
            path.write_bytes(data)
        manifest[name] = {"url": url, "sha256": digest(path)}
    if LOCK.exists() and json.loads(LOCK.read_text()) != manifest:
        raise ValueError("Data hash mismatch")
    LOCK.write_text(json.dumps(manifest, indent=2) + "\n")


def aligned(groups, seen):
    keys = list(groups)
    ids = groups[keys[0]].keys()
    if any(row.keys() != ids for row in groups.values()):
        raise ValueError("Mismatched translation IDs")
    filtered = {k: [] for k in keys}
    for idx in ids:
        row = [groups[k][idx] for k in keys]
        if all(text.strip() and text not in seen for text in row):
            for key, text in zip(keys, row, strict=True):
                filtered[key].append(text)
            seen.update(row)
    if not filtered[keys[0]]:
        raise ValueError("No aligned examples")
    return filtered


def load():
    seen = set()
    for split in ("train", "dev", "test"):
        read_split(split, seen)
    for name, item in json.loads(Path("external.json").read_text()).items():
        if digest(ROOT / name) != item["sha256"]:
            raise ValueError(name)
        seen.update((ROOT / name).read_text(encoding="utf8").splitlines())
    for name, item in json.loads(LOCK.read_text()).items():
        if digest(DIR / name) != item["sha256"]:
            raise ValueError(name)
    questions = {}
    utterances = {}
    with tarfile.open(DIR / "massive.tar.gz") as archive:
        for key, locale in LOCALES.items():
            source = DIR / ("v2-" + CODES[key][0] + ".jsonl")
            entries = map(json.loads, source.read_bytes().splitlines())
            questions[key] = {
                (r["link"], str(r["question_number"])): r["question"] for r in entries
            }
            with archive.extractfile("1.1/data/" + locale + ".jsonl") as stream:
                utterances[key] = {
                    str(r["id"]): r["utt"]
                    for r in map(json.loads, stream)
                    if r["partition"] == "test"
                }
            if len(questions[key]) != 900 or len(utterances[key]) != 2974:
                raise ValueError((key, len(questions[key]), len(utterances[key])))
    return {"belebele": aligned(questions, seen), "massive": aligned(utterances, seen)}


if __name__ == "__main__":
    fetch()
    for corpus, groups in load().items():
        print(corpus, {k: len(v) for k, v in groups.items()})
