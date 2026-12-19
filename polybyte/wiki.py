"""Read only the required prefixes of pinned Wikipedia Parquet shards."""

import re
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path("data/scale")
LANGS = ["en", "hi", "ar", "zh", "es", "ja", "bn", "mr", "ta", "te"]
WIKI = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101."
SHARDS = dict(zip(LANGS, [41, 2, 7, 6, 13, 15, 2, 1, 2, 2], strict=True))
END = re.compile(r"(?<=[。！？])|(?<=[.!?।؟])\s+|\n+")
SCRIPT = dict(
    zip(
        LANGS,
        [
            "a-zA-Z",
            "ऀ-ॿ",
            "؀-ۿ",
            "一-鿿",
            "a-zA-Z",
            "ぁ-ヿ一-鿿",
            "ঀ-৿",
            "ऀ-ॿ",
            "஀-௿",
            "ఀ-౿",
        ],
        strict=True,
    )
)


def download(url, span):
    for i in range(5):
        try:
            with urlopen(
                Request(url, headers={"Range": "bytes=" + span}), timeout=100
            ) as r:
                if r.status != 206:
                    raise ValueError("Range required")
                content = r.headers["Content-Range"]
                raw = r.read()
                first, last = map(int, content.split("/")[0].split()[1].split("-"))
                if len(raw) != last - first + 1 or (
                    not span.startswith("-") and first != int(span.split("-")[0])
                ):
                    raise ValueError(content)
                return raw, int(content.split("/")[-1])
        except OSError:
            if i == 4:
                raise
            time.sleep(i + 1)


def collect(lang):
    import pyarrow.parquet as pq

    path = ROOT / (lang + ".txt")
    if path.exists():
        return
    url = WIKI + lang + f"/train-00000-of-{SHARDS[lang]:05d}.parquet"
    footer, size = download(url, "-65536")
    need = struct.unpack("<I", footer[-8:-4])[0] + 8
    if need > len(footer):
        footer, size = download(url, f"-{need}")
    local = ROOT / (lang + ".part")
    with local.open("wb") as f:
        f.write(b"PAR1")
        f.seek(size - len(footer))
        f.write(footer)
    script = re.compile("[" + SCRIPT[lang] + "]")
    sentences = {}
    with pq.ParquetFile(local) as pf, local.open("r+b") as f:
        col = pf.schema.names.index("text")
        upto = 0
        group = 0
        while group < pf.num_row_groups and len(sentences) < 103000:
            chunk = pf.metadata.row_group(group).column(col)
            end = (
                chunk.dictionary_page_offset or chunk.data_page_offset
            ) + chunk.total_compressed_size
            if end > upto:
                stop = min(size, max(end, upto + 12 * 1024 * 1024))
                raw, _ = download(url, f"{upto}-{stop - 1}")
                f.seek(upto)
                f.write(raw)
                f.flush()
                upto += len(raw)
            texts = pf.read_row_group(group, columns=["text"]).column(0)
            for doc in texts:
                for raw in END.split(doc.as_py()):
                    line = " ".join(raw.split())
                    if (
                        14 <= len(line) <= 160
                        and line[-1] in ".!?।؟。！？"
                        and len(script.findall(line)) >= len(line) * 0.40
                    ):
                        sentences[line] = None
            group += 1
            if group % 5 == 1:
                print(lang, group, upto, len(sentences), flush=True)
    if len(sentences) < 103000:
        raise ValueError((lang, len(sentences)))
    path.write_bytes(("\n".join(list(sentences)[:103000]) + "\n").encode())
    local.unlink()
    print(lang, "complete", flush=True)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(collect, LANGS))
