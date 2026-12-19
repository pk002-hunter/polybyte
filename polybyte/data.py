"""Download pinned CoNLL-U files and isolate exact sentence duplicates."""

import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

SOURCES = {
    "en_ewt": ("English-EWT", "BY-SA 4.0"),
    "hi_hdtb": ("Hindi-HDTB", "BY-NC-SA 4.0"),
    "ar_padt": ("Arabic-PADT", "BY-NC-SA 3.0"),
    "zh_gsd": ("Chinese-GSD", "BY-SA 4.0"),
    "es_ancora": ("Spanish-AnCora", "BY 4.0"),
    "ja_gsd": ("Japanese-GSD", "BY-SA 4.0"),
}
SPLITS = ("train", "dev", "test")
LOCK = Path("sources.json")


def fetch(name):
    repo = SOURCES[name.split("-")[0]][0]
    url = f"https://raw.githubusercontent.com/UniversalDependencies/UD_{repo}/r2.15/{name}"
    path = Path("data", name)
    if not path.exists():
        for attempt in range(4):
            try:
                with urlopen(url, timeout=90) as response:
                    raw = response.read()
                if b"# text = " not in raw or not raw.endswith(b"\n"):
                    raise ValueError(f"Invalid dataset: {url}")
                path.write_bytes(raw)
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(name, digest[:10], flush=True)
    return name, {"sha256": digest, "url": url}


def download():
    Path("data").mkdir(exist_ok=True)
    names = [f"{key}-ud-{split}.conllu" for key in SOURCES for split in SPLITS]
    with ThreadPoolExecutor(5) as pool:
        manifest = dict(pool.map(fetch, names))
    if LOCK.exists() and json.loads(LOCK.read_text()) != manifest:
        raise ValueError("Source hash mismatch")
    LOCK.write_text(json.dumps(manifest, indent=2) + "\n")


def read_split(split, seen, limit=None):
    manifest = json.loads(LOCK.read_text())
    result = {}
    for key in SOURCES:
        name = f"{key}-ud-{split}.conllu"
        raw = Path("data", name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest[name]["sha256"]:
            raise ValueError(name)
        rows = []
        for line in raw.decode("utf8").split("\n"):
            if line.startswith("# text = "):
                text = line[9:].removesuffix("\r")
                if text and text not in seen:
                    rows.append(text)
                    seen.add(text)
        random.Random(1729).shuffle(rows)
        if len(rows) < (limit or 1):
            raise ValueError(f"Insufficient sentences: {name} ({len(rows)})")
        result[key] = rows[:limit]
    return result


if __name__ == "__main__":
    download()
