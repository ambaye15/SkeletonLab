"""Move large sprites out of generated JavaScript for on-demand loading."""

import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "docs/assets"


def main():
    destination = ROOT / "sheets"
    destination.mkdir(exist_ok=True)
    for kind in ("trials", "dense"):
        path = ROOT / (kind + ".js")
        pre = "window.SL_" + kind.upper() + "="
        text = path.read_text(encoding="utf8").strip()
        if not text.startswith(pre) or not text.endswith(";"):
            raise ValueError(str(path))
        data = json.loads(text[len(pre) : -1])
        for task, views in data.items():
            for name, v in views.items():
                target = destination / f"{kind}-{task}-{name}.webp"
                asset = target.relative_to(ROOT.parent).as_posix()
                if v["img"] == asset and target.is_file():
                    continue
                mime, _, content = v["img"].partition(",")
                if mime != "data:image/webp;base64":
                    raise ValueError(f"Missing sprite for {task} {name}")
                target.write_bytes(base64.b64decode(content, validate=True))
                v["img"] = asset
        path.write_text(
            pre + json.dumps(data, separators=(",", ":"), allow_nan=False) + ";\n",
            encoding="utf8",
        )


if __name__ == "__main__":
    main()
