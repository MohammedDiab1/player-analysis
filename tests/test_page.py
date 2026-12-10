"""The app is one page of JavaScript: a syntax error anywhere stops all of it."""

import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).parents[1] / "src/player_analysis/ui/static/index.html"


def test_page_script_parses(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    html = PAGE.read_text()
    script = tmp_path / "page.js"
    script.write_text(html[html.index("<script>") + 8:html.rindex("</script>")])
    got = subprocess.run([node, "--check", str(script)], capture_output=True, text=True)
    assert got.returncode == 0, got.stderr
