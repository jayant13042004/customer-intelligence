from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
_configured_data_dir = Path(os.environ.get("DATA_DIR", "data/raw"))
RAW = _configured_data_dir if _configured_data_dir.is_absolute() else ROOT / _configured_data_dir
ARTIFACTS = ROOT / "artifacts"
APP_ASSETS = ROOT / "app_assets"
