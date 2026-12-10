"""Run the documented example without mocks, network access or GPU training."""
from pathlib import Path
import runpy
import zipfile


def test_synthetic_quickstart_end_to_end(tmp_path):
    root = Path(__file__).resolve().parents[1]
    run_demo = runpy.run_path(str(root / "examples" / "quickstart.py"))["run_demo"]
    result = run_demo(tmp_path / "demo")
    assert result.scib is None  # the lightweight demo explicitly skips scIB
    assert not result.summary().empty
    assert "Rare" in result.rare_metrics["cell_type"].astype(str).tolist()
    assert result.interactive_report_path.is_file()
    assert "<html" in result.interactive_report_path.read_text(encoding="utf-8").lower()
    assert result.pdf_path.read_bytes().startswith(b"%PDF")
    assert result.bundle_path.is_file()
    with zipfile.ZipFile(result.bundle_path) as bundle:
        assert bundle.testzip() is None
        assert any(name.endswith("results.json") for name in bundle.namelist())
        assert any(name.endswith("interactive_report.html") for name in bundle.namelist())
