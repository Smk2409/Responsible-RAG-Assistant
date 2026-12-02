import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.rag import RAGPipeline  # noqa: E402


@pytest.fixture()
def pipeline(tmp_path):
    s = get_settings()
    s.index_dir = str(tmp_path / "index")
    p = RAGPipeline(s)
    p.build(str(ROOT / "data" / "sample_docs"))
    return p
