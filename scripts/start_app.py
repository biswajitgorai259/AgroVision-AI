"""
Resilient Streamlit launcher for AgroVision AI.
Verifies Python dependencies are available (auto-bootstrapping pip3/requirements.txt
if running on a fresh container) and starts Streamlit on port 3000.
"""

from __future__ import annotations

import fcntl
import importlib.util
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("OMP_NUM_THREADS", "2")

ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS_PATH = ROOT / "requirements.txt"
REQUIRED_MODULES = (
    "streamlit",
    "cv2",
    "plotly",
    "dotenv",
    "google.genai",
    "sqlalchemy",
    "psycopg",
)


def _dependencies_ready() -> bool:
    for mod in REQUIRED_MODULES:
        try:
            if importlib.util.find_spec(mod) is None:
                return False
        except (ImportError, ModuleNotFoundError, ValueError):
            return False
    for ml_mod in ("ai_edge_litert", "tensorflow"):
        try:
            if importlib.util.find_spec(ml_mod) is not None:
                return True
        except (ImportError, ModuleNotFoundError, ValueError):
            pass
    return False


def _ensure_pip_and_deps() -> None:
    lock_path = Path("/tmp/agrovision_pip_install.lock")
    with open(lock_path, "w", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            if _dependencies_ready():
                return
            pip_conf = Path("/etc/pip.conf")
            if not pip_conf.exists():
                try:
                    pip_conf.write_text(
                        "[global]\nbreak-system-packages = true\nno-cache-dir = true\n",
                        encoding="utf-8",
                    )
                except OSError:
                    pass

            if subprocess.run(["which", "pip3"], capture_output=True).returncode != 0:
                tmp_pip = Path("/tmp/get-pip.py")
                urllib.request.urlretrieve("https://bootstrap.pypa.io/get-pip.py", str(tmp_pip))
                subprocess.check_call([sys.executable, str(tmp_pip), "--break-system-packages"])
                tmp_pip.unlink(missing_ok=True)

            subprocess.check_call(
                ["pip3", "install", "--break-system-packages", "--no-cache-dir", "-r", str(REQUIREMENTS_PATH)]
            )
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def main() -> None:
    os.chdir(str(ROOT))
    if not _dependencies_ready():
        _ensure_pip_and_deps()

    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.port=3000",
        "--server.address=0.0.0.0",
        "--server.headless=true",
    ]
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    main()
