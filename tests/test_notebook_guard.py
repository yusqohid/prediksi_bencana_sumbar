import json
import re
from pathlib import Path

from bencana import config


def test_tidak_ada_angka_metrik_hardcoded():
    path = config.NOTEBOOK_DIR / "01_laporan_permodelan.ipynb"
    nb = json.loads(path.read_text(encoding="utf-8"))
    md = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    assert not re.search(r"\b0\.\d{4,}\b", md), "metrik 4-desimal tidak boleh ditulis manual di markdown"
    assert not re.search(r"\b\d{3,4}/\d{1,4}\b", md), "rasio TP/total tidak boleh ditulis manual"
