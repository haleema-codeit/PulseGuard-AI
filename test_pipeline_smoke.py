import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.pipeline import analyze_video


def test_pipeline_module_exports_analyze_video():
    assert callable(analyze_video)
