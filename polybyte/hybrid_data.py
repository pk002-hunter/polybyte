"""Fresh FLORES dev and XL-Sum validation, filtered against the prior benchmark."""

import json
import random
import subprocess
from concurrent.futures import ThreadPoolExecutor

from .external import FLORES, digest
from .hybrid import RESULT
from .scale_cpu import OUT, TRAIN
from .scale_data import XL, XL_CODES, fingerprint
from .wiki import LANGS, ROOT

DIR = ROOT / "hybrid"
CODES = [
    "eng_Latn",
    "hin_Deva",
    "arb_Arab",
    "zho_Hans",
    "spa_Latn",
    "jpn_Jpan",
    "ben_Beng",
    "mar_Deva",
    "tam_Taml",
    "tel_Telu",
]


def fetch(item):
    name, url = item
    path = DIR / name
    if not path.exists():
        tmp = path.with_suffix(".part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--connect-timeout",
                "15",
                "--max-time",
                "120",
                url,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        tmp.replace(path)
    print(name, path.stat().st_size, flush=True)
    return name, {"url": url, "sha256": digest(path)}


def prepare():
    import pyarrow.parquet as pq

    DIR.mkdir(parents=True, exist_ok=True)
    RESULT.mkdir(exist_ok=True)
    urls = {}
    for k, code, x in zip(LANGS, CODES, XL_CODES, strict=True):
        urls["dev-" + k] = FLORES.replace("devtest/", "dev/") + code + ".dev"
        urls["val-" + k] = XL + x + "/validation/0000.parquet"
    with ThreadPoolExecutor(5) as pool:
        files = dict(pool.map(fetch, urls.items()))
    prev = json.loads((OUT / "data.json").read_text())
    if digest(TRAIN) != prev["train"] or digest(ROOT / "test.json") != prev["test"]:
        raise ValueError("Scale data mismatch")
    with TRAIN.open(encoding="utf8") as f:
        seen = {fingerprint(line) for line in f}
    for group in json.loads((ROOT / "test.json").read_text(encoding="utf8")).values():
        for rows in group.values():
            seen.update(map(fingerprint, rows))
    aligned = []
    for row in zip(
        *[(DIR / ("dev-" + k)).read_text(encoding="utf8").splitlines() for k in LANGS],
        strict=True,
    ):
        if all(t.strip() and fingerprint(t) not in seen for t in row):
            aligned.append(row)
            seen.update(map(fingerprint, row))
    test = {"flores": dict(zip(LANGS, zip(*aligned), strict=True)), "xlsum": {}}
    for k in LANGS:
        summaries = (
            pq.ParquetFile(DIR / ("val-" + k))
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
            raise ValueError((k, len(rows)))
        test["xlsum"][k] = rows
    path = DIR / "test.json"
    path.write_bytes(json.dumps(test, ensure_ascii=False).encode())
    info = {
        "sources": files,
        "sha256": digest(path),
        "rows": {ds: len(v["en"]) for ds, v in test.items()},
    }
    dest = RESULT / "sources.json"
    if dest.exists() and json.loads(dest.read_text()) != info:
        raise ValueError("Sources changed")
    dest.write_text(json.dumps(info, indent=2) + "\n")
    print(info["rows"])


if __name__ == "__main__":
    prepare()
