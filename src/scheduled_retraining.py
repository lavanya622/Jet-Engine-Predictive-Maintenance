
import subprocess
import sys
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"

LOG_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / "retraining_log.txt"

def log_message(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(f"[{timestamp}] {message}\n")

def run_training():
    scripts = [
        "src/preprocessing.py",
        "src/train.py",
        "src/train_lstm.py"
    ]

    for script in scripts:
        log_message(f"Starting {script}")

        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / script)],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True
        )

        if result.stdout:
            log_message(result.stdout)

        if result.stderr:
            log_message(result.stderr)

        if result.returncode != 0:
            log_message(f"FAILED: {script}")
            raise RuntimeError(f"Training failed: {script}")

        log_message(f"Completed {script}")

    log_message("Scheduled retraining completed successfully.")

if __name__ == "__main__":
    try:
        run_training()
        print("Retraining completed successfully!")

    except Exception as error:
        log_message(f"ERROR: {error}")
        print(f"Retraining failed: {error}")
        sys.exit(1)