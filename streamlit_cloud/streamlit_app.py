"""Entry point for Streamlit Community Cloud.

Point the app at `streamlit_cloud/streamlit_app.py`. Streamlit Cloud then installs the CPU-only
dependencies in this folder's requirements.txt (the root requirements.txt pins CUDA builds for local
training). On first start the bundled sample tiles are copied into data/TestData/img, where the
dashboard looks for tiles; then the normal dashboard in ../app.py runs unchanged.
"""
import runpy
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TILES = ROOT / "data" / "TestData" / "img"
TILES.mkdir(parents=True, exist_ok=True)
for tile in (ROOT / "sample_tiles").glob("*.h5"):
    target = TILES / tile.name
    if not target.exists():
        shutil.copy2(tile, target)

runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
