"""Bundle the static documentation as one offline HTML file with embedded media."""

import argparse
import base64
import json
import re
from pathlib import Path

from .check_demo import DOCS
from .check_demo import main as verify

TYPES = {
    ".mp4": "video/mp4",
    ".csv": "text/csv",
    ".pdf": "application/pdf",
    ".svg": "image/svg+xml",
    ".webp": "image/webp",
    ".ttf": "font/ttf",
}


def data(path):
    return (
        "data:"
        + TYPES[path.suffix]
        + ";base64,"
        + base64.b64encode(path.read_bytes()).decode("ascii")
    )


def bundle(output):
    if output.exists() or output.resolve().is_relative_to(DOCS):
        raise ValueError("Use a new path outside docs.")
    verify()
    page = (DOCS / "index.html").read_text(encoding="utf8")
    css = (DOCS / "style.css").read_text(encoding="utf8")
    for p in sorted((DOCS / "assets/fonts").glob("*.ttf")):
        css = css.replace(p.relative_to(DOCS).as_posix(), data(p))
    credits = "\n".join(
        f.read_text(encoding="utf8")
        for f in sorted((DOCS / "assets/fonts").glob("*-license.txt"))
    )
    css += "\n/* " + credits.replace("*/", "* /") + " */\n"
    page = page.replace(
        '<link rel="stylesheet" href="style.css">', "<style>" + css + "</style>"
    )
    for name in ["logo.svg", "assets/walk.webp"]:
        page = page.replace('"' + name + '"', '"' + data(DOCS / name) + '"')
    page = re.sub(r'<link rel="preload" [^>]+>', "", page)
    scripts = re.findall(r'<script defer src="(.*?)"></script>', page)
    page = re.sub(r'<script defer src=".*?"></script>', "", page)
    files = {
        p.relative_to(DOCS).as_posix(): data(p)
        for p in sorted((DOCS / "assets").rglob("*"))
        if p.suffix in (".mp4", ".webp", ".csv", ".pdf") and p.name != "walk.webp"
    }
    code = ["window.SL_FILES=" + json.dumps(files, separators=(",", ":")) + ";"]
    code.append("""for(const a of document.querySelectorAll('a[href^="assets/data/"]')){
    const path=a.getAttribute('href');
    a.download=path.split('/').pop();
    a.href=window.SL_FILES[path];
}""")
    code += [(DOCS / p).read_text(encoding="utf8") for p in scripts]
    content = "\n".join(code)
    if "</script" in content.lower():
        raise ValueError("Unexpected closing tag")
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(
        page.replace("</body>", "<script>" + content + "</script>\n</body>"),
        encoding="utf8",
    )
    print(f"{output} · {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    bundle(parser.parse_args().output)
