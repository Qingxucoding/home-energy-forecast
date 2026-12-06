"""Shared output and font settings for offline report figures."""
import os
from pathlib import Path

from matplotlib import font_manager


def output_directory():
    directory = Path(os.environ.get("TOPIC7_FIGURE_DIR", "build/figures"))
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def chinese_font():
    path = os.environ.get("TOPIC7_CJK_FONT")
    if path:
        font_manager.fontManager.addfont(path)
        return font_manager.FontProperties(fname=path).get_name()
    for name in ("DengXian", "Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            continue
    raise RuntimeError("Install a CJK font or set TOPIC7_CJK_FONT to its file.")
