import os
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "sample_comment_replies.py"


def test_help_prints_the_usage_and_runs_nothing():
    """Without argument parsing, `--help` ran the live comment read and drafted replies with the model."""
    # No credentials or .env reach the child: if parsing ever moved below the work, it fails instead of reading live comments.
    env = {"PATH": os.environ.get("PATH", ""), "HOME": "/nonexistent"}
    done = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True, timeout=120, env=env, cwd="/"
    )
    assert done.returncode == 0
    assert done.stdout.startswith("usage: sample_comment_replies.py")
