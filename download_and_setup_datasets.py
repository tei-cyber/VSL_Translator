import os
import argparse
from pathlib import Path

# Base directories
BASE_DIR = Path("./datasets")
JESTER_DIR = BASE_DIR / "negatives" / "jester"

def ensure_directories():
    """Create directory structure for Jester dataset."""
    JESTER_DIR.mkdir(parents=True, exist_ok=True)
    print("📁 Verified/Created directory structure under ./datasets/negatives/jester")

def try_kaggle_download(dataset_slug, target_dir):
    """Attempts downloading a dataset using Kaggle CLI API if installed."""
    try:
        import subprocess
        print(f"Running: kaggle datasets download -d {dataset_slug} -p {target_dir} --unzip")
        res = subprocess.run(
            ["kaggle", "datasets", "download", "-d", dataset_slug, "-p", str(target_dir), "--unzip"],
            check=True,
            capture_output=True,
            text=True
        )
        print(f"✅ Kaggle download complete for {dataset_slug}")
    except FileNotFoundError:
        print(f"ℹ️ Kaggle CLI not installed or not in PATH. Run `pip install kaggle` and configure `~/.kaggle/kaggle.json` to auto-fetch {dataset_slug}.")
    except Exception as err:
        print(f"⚠️ Kaggle download failed: {err}")

def setup_jester():
    """Attempts Kaggle download for TwentyBN Jester dataset."""
    print("\n-----------------------------------------------------------")
    print("📊 Setting up TwentyBN Jester Dataset")
    print("-----------------------------------------------------------")
    print("\nAttempting Jester Dataset download via Kaggle...")
    try_kaggle_download("toxicmender/20bn-jester", JESTER_DIR)

def print_summary():
    """Print directory counts and status report."""
    print("\n===========================================================")
    print("📋 DATASET SUMMARY & READINESS REPORT")
    print("===========================================================")
    print(f"1. Jester Negatives ({JESTER_DIR}): {len(list(JESTER_DIR.rglob('*')))} files")
    print("===========================================================")

if __name__ == "__main__":
    ensure_directories()
    setup_jester()
    print_summary()
