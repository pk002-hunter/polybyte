"""Pin and filter two external evaluation corpora. Never used in training."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from .data import SOURCES, read_split

ROOT = Path("data/external")
LOCK = Path("external.json")
FLORES = "https://huggingface.co/datasets/DGME/FLORES-200/resolve/8a8758a392e429432f6e95fcac1445550a4d3ccd/devtest/"
LASER = "https://raw.githubusercontent.com/facebookresearch/LASER/main/data/tatoeba/v1/"
CODES = {
    "en_ewt": ("eng_Latn", "hin-eng.eng"),
    "hi_hdtb": ("hin_Deva", "hin-eng.hin"),
    "ar_padt": ("arb_Arab", "ara-eng.ara"),
    "zh_gsd": ("zho_Hans", "cmn-eng.cmn"),
    "es_ancora": ("spa_Latn", "spa-eng.spa"),
    "ja_gsd": ("jpn_Jpan", "jpn-eng.jpn"),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_one(item):
    name, url = item
    path = ROOT / name
    if not path.exists():
        for attempt in range(4):
            try:
                with urlopen(url, timeout=90) as stream:
                    data = stream.read()
                if len(data.decode("utf8").splitlines()) < 900:
                    raise ValueError(url)
                path.write_bytes(data)
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    print(name, len(path.read_bytes().splitlines()), flush=True)
    return name, {"url": url, "sha256": digest(path)}


def download():
    ROOT.mkdir(parents=True, exist_ok=True)
    files = {}
    for key, (flores, tatoeba) in CODES.items():
        files["flores-" + key] = FLORES + flores + ".devtest"
        files["tatoeba-" + key] = LASER + "tatoeba." + tatoeba
    with ThreadPoolExecutor(6) as pool:
        manifest = dict(pool.map(fetch_one, files.items()))
    if LOCK.exists() and json.loads(LOCK.read_text()) != manifest:
        raise ValueError("External corpus hashes changed")
    LOCK.write_text(json.dumps(manifest, indent=2) + "\n")


def load():
    seen = set()
    for split in ("train", "dev", "test"):
        read_split(split, seen)
    manifest = json.loads(LOCK.read_text())
    groups = {}
    for corpus in ("flores", "tatoeba"):
        rows = {}
        for key in SOURCES:
            name = corpus + "-" + key
            path = ROOT / name
            if digest(path) != manifest[name]["sha256"]:
                raise ValueError(name)
            rows[key] = path.read_text(encoding="utf8").splitlines()
        groups[corpus] = {key: [] for key in rows}
        if corpus == "flores":
            for aligned in zip(*rows.values(), strict=True):
                if all(text.strip() and text not in seen for text in aligned):
                    for key, text in zip(rows, aligned, strict=True):
                        groups[corpus][key].append(text)
                    seen.update(aligned)
        else:
            for key, items in rows.items():
                for text in items:
                    if text.strip() and text not in seen:
                        groups[corpus][key].append(text)
                        seen.add(text)
    return groups


if __name__ == "__main__":
    download()
