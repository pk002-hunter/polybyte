import json
from pathlib import Path


def build():
    folder = Path("dashboard")
    raw = json.loads(Path("hybrid/summary.json").read_text())
    script = "const BENCHMARK=" + json.dumps(raw, separators=(",", ":")) + ";\n"
    (folder / "results.js").write_text(script, encoding="utf8")
    html = (folder / "index.html").read_text(encoding="utf8")
    html = html.replace(
        '<link rel="stylesheet" href="style.css">',
        "<style>" + (folder / "style.css").read_text(encoding="utf8") + "</style>",
    )
    for name in ("results.js", "app.js"):
        html = html.replace(
            f'<script src="{name}"></script>',
            "<script>" + (folder / name).read_text(encoding="utf8") + "</script>",
        )
    Path("dist").mkdir(exist_ok=True)
    Path("dist/Polybyte.html").write_text(html, encoding="utf8")


if __name__ == "__main__":
    build()
