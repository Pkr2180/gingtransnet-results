"""pytest entry for the script-style test_v2_fixes.py (pytest collected 0 tests from it)."""
import subprocess
import sys
from pathlib import Path


def test_v2_fixes_script_passes():
    here = Path(__file__).parent
    p = subprocess.run([sys.executable, "test_v2_fixes.py"], cwd=here,
                       capture_output=True, text=True, timeout=600)
    assert p.returncode == 0, p.stdout[-800:] + p.stderr[-800:]
    assert "All fixes verified locally." in p.stdout
