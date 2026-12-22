"""Entry point for Streamlit Community Cloud.

Point the app at `streamlit_cloud/streamlit_app.py`. Streamlit Cloud then installs the CPU-only
dependencies in this folder's requirements.txt (the root requirements.txt pins CUDA builds for local
training). On first start the bundled sample tiles are copied into data/TestData/img, where the
dashboard looks for tiles; then the normal dashboard in ../app.py runs unchanged.
"""
import runpy
import shutil
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
TILES = ROOT / "data" / "TestData" / "img"
TILES.mkdir(parents=True, exist_ok=True)
# Samples shipped earlier; the running server still has its copies of them.
for number in (1000, 1001, 1004, 1005, 1006):
    old = f"chimanimani_s2_{number}.h5"
    if not (ROOT / "sample_tiles" / old).exists():
        (TILES / old).unlink(missing_ok=True)
for tile in (ROOT / "sample_tiles").glob("*.h5"):
    target = TILES / tile.name
    if not target.exists():
        shutil.copy2(tile, target)



def reload_after_update():
    """Drop in-memory project code and results that predate a git update.

    Streamlit Cloud pulls new commits into the running server without
    restarting it. This script and app.py are re-read on every run, but the
    modules in src/ (and the model and scaling values they cache) stay as first
    imported, so an updated app kept predicting with the old code.
    """
    watched = [*(ROOT / "src").glob("*.py"), *(ROOT / "models").rglob("*.*")]
    version = tuple(sorted((str(p), p.stat().st_mtime_ns) for p in watched))
    if getattr(sys, "_cosmoeye_version", None) == version:
        return
    src = str(ROOT / "src")
    for name, module in list(sys.modules.items()):
        if (getattr(module, "__file__", None) or "").startswith(src):
            del sys.modules[name]
    st.cache_data.clear()
    sys._cosmoeye_version = version


reload_after_update()
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
