from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .wiki import LANGS

ROOT = Path("data/savings")
BASE = "https://object.pouta.csc.fi/OPUS-"
DATASETS = {"ted": "TED2020/v1", "gnome": "GNOME/v1"}


def sources():
    for ds, repo in DATASETS.items():
        for lang in LANGS:
            code = ("zh_cn" if ds == "ted" else "zh_CN") if lang == "zh" else lang
            yield ds + "-" + lang + ".gz", BASE + repo + "/mono/" + code + ".txt.gz"


import time
import zlib
from urllib.request import Request, urlopen


def fetch(item):
    name, url = item
    path = ROOT / ("prefix-" + name)
    if not path.exists():
        for i in range(4):
            try:
                with urlopen(
                    Request(url, headers={"Range": "bytes=0-524287"}), timeout=50
                ) as response:
                    raw = response.read(524288)
                    if response.status == 206 and not response.headers[
                        "Content-Range"
                    ].startswith("bytes 0-"):
                        raise ValueError(url)
                if len(raw) < 524288 and not zlib.decompressobj(31).decompress(raw):
                    raise ValueError(name)
                path.write_bytes(raw)
                break
            except OSError:
                if i == 3:
                    raise
                time.sleep(2**i)
    print(name, path.stat().st_size, flush=True)


def lines(name):
    raw = (ROOT / ("prefix-" + name)).read_bytes()
    decoded = zlib.decompressobj(31).decompress(raw)
    return decoded.rsplit(b"\n", 1)[0].decode("utf8").splitlines()


def prepare():
    import json
    import random
    import re

    from .external import digest
    from .hybrid import RESULT as previous
    from .savings import RESULT
    from .scale_cpu import OUT, TRAIN
    from .scale_data import fingerprint
    from .wiki import ROOT as old
    from .wiki import SCRIPT

    if digest(TRAIN) != json.loads((OUT / "data.json").read_text())["train"]:
        raise ValueError("Training data changed")
    with TRAIN.open(encoding="utf8") as stream:
        seen = {fingerprint(text) for text in stream}
    for path, lock, key in [
        (old / "test.json", OUT / "data.json", "test"),
        (old / "hybrid/test.json", previous / "sources.json", "sha256"),
    ]:
        if digest(path) != json.loads(lock.read_text())[key]:
            raise ValueError(path)
        for groups in json.loads(path.read_text(encoding="utf8")).values():
            for texts in groups.values():
                seen.update(map(fingerprint, texts))
    manifest = {}
    test = {ds: {} for ds in DATASETS}
    for name, url in sources():
        ds, lang = name[:-3].split("-")
        script = re.compile("[" + SCRIPT[lang] + "]")
        items = lines(name)
        random.Random(1729).shuffle(items)
        limit = 1200 if ds == "ted" else 450
        texts = []
        for line in items:
            text = line.strip()
            if (
                not 10 <= len(text) <= 350
                or text.startswith("@@")
                or len(script.findall(text)) < 0.4 * len(text)
            ):
                continue
            key = fingerprint(text)
            if key not in seen:
                texts.append(text)
                seen.add(key)
                if len(texts) == limit:
                    break
        if len(texts) != limit:
            raise ValueError((name, len(texts)))
        test[ds][lang] = texts
        manifest[name] = {
            "url": url,
            "prefix_sha256": digest(ROOT / ("prefix-" + name)),
            "rows": len(texts),
        }
    path = ROOT / "test.json"
    data = json.dumps(test, ensure_ascii=False).encode()
    import hashlib

    info = {"sources": manifest, "sha256": hashlib.sha256(data).hexdigest()}
    RESULT.mkdir(exist_ok=True)
    lock = RESULT / "sources.json"
    if lock.exists() and json.loads(lock.read_text()) != info:
        raise ValueError("External evaluation changed")
    path.write_bytes(data)
    lock.write_text(json.dumps(info, indent=2) + "\n")
    print("Retained", sum(x["rows"] for x in manifest.values()), flush=True)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch, sources()))
    prepare()
