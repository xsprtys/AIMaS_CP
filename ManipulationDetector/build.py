

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
APP = ROOT / "app.py"
MODEL_SRC = ROOT / "propaganda_classifier" / "final"
VENV = ROOT / "venv_cpu"
NAME = "ManipulationDetector"
DIST = ROOT / "dist" / NAME

DEBUG_CONSOLE = False
CONVERT_FP16 = True

EXCLUDES = ["matplotlib", "pandas", "IPython", "notebook", "tkinter", "scipy", "sklearn"]


def run(cmd):
    print(">", " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True)


def folder_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1024 / 1024


def main():
    py = VENV / "Scripts" / "python.exe"


    if not py.exists():
        run([sys.executable, "-m", "venv", VENV])
    run([py, "-m", "pip", "install", "--upgrade", "pip"])
    run([py, "-m", "pip", "install", "torch", "--index-url", "https://download.pytorch.org/whl/cpu"])
    run([py, "-m", "pip", "install", "transformers", "PyQt6", "numpy", "pyinstaller"])

    cmd = [
        py, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir",
        "--name", NAME,
        "--contents-directory", "lib",
    ]
    if not DEBUG_CONSOLE:
        cmd.append("--windowed")
    for module in EXCLUDES:
        cmd += ["--exclude-module", module]
    cmd.append(APP)
    run(cmd)


    model_dst = DIST / "model"
    if model_dst.exists():
        shutil.rmtree(model_dst)

    if CONVERT_FP16:
        code = f"""
from transformers import AutoTokenizer, AutoModelForSequenceClassification
src = r"{MODEL_SRC}"
dst = r"{model_dst}"
model = AutoModelForSequenceClassification.from_pretrained(src).half()
model.save_pretrained(dst)
AutoTokenizer.from_pretrained(src).save_pretrained(dst)
"""
        run([py, "-c", code])
        for name in ("label_columns.json", "thresholds.json"):
            shutil.copy2(MODEL_SRC / name, model_dst / name)
    else:
        shutil.copytree(MODEL_SRC, model_dst)

    print(f"\nГотово: {DIST}")
    print(f"Общий размер: {folder_size_mb(DIST):.0f} МБ")


if __name__ == "__main__":
    main()