"""Run training as a subprocess and parse results."""
import os
import subprocess
import re
import time


def run_training(config_path, timeout_seconds=3600, log_dir="logs"):
    """Run train.py as a subprocess and capture results.

    Args:
        config_path: Path to config.json
        timeout_seconds: Max training time before killing
        log_dir: Directory to save stdout/stderr logs

    Returns:
        dict with keys: success, val_dice, best_epoch, train_loss, time_sec, error
    """
    os.makedirs(log_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"train_{timestamp}.log")

    script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_script = os.path.join(script_dir, "train.py")

    cmd = ["python", train_script, "--config", config_path]

    result = {
        "success": False,
        "val_dice": 0.0,
        "best_epoch": 0,
        "train_loss": 0.0,
        "time_sec": 0,
        "error": None,
        "log_file": log_file,
    }

    start_time = time.time()

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            cwd=script_dir,
        )
        elapsed = time.time() - start_time
        result["time_sec"] = int(elapsed)

        # Save log
        with open(log_file, "w") as f:
            f.write(f"CMD: {' '.join(cmd)}\n")
            f.write(f"RETURN CODE: {proc.returncode}\n")
            f.write(f"ELAPSED: {elapsed:.1f}s\n")
            f.write("=" * 60 + "\nSTDOUT:\n" + proc.stdout)
            if proc.stderr:
                f.write("\n" + "=" * 60 + "\nSTDERR:\n" + proc.stderr)

        if proc.returncode != 0:
            result["error"] = f"Exit code {proc.returncode}"
            # Try to extract useful error from stderr
            if proc.stderr:
                last_lines = proc.stderr.strip().split('\n')[-3:]
                result["error"] += ": " + " | ".join(last_lines)
            return result

        # Parse RESULT line from stdout
        # Format: RESULT val_dice=X.XXXX best_epoch=N train_loss=X.XX time_sec=N
        for line in proc.stdout.split('\n'):
            if line.startswith("RESULT "):
                match = re.search(r'val_dice=([\d.]+)', line)
                if match:
                    result["val_dice"] = float(match.group(1))
                    result["success"] = True

                match = re.search(r'best_epoch=(\d+)', line)
                if match:
                    result["best_epoch"] = int(match.group(1))

                match = re.search(r'train_loss=([\d.]+)', line)
                if match:
                    result["train_loss"] = float(match.group(1))

                match = re.search(r'time_sec=(\d+)', line)
                if match:
                    result["time_sec"] = int(match.group(1))
                break

        if not result["success"]:
            result["error"] = "No RESULT line found in stdout"

    except subprocess.TimeoutExpired:
        result["error"] = f"Training timed out after {timeout_seconds}s"
        result["time_sec"] = timeout_seconds
    except Exception as e:
        result["error"] = str(e)
        result["time_sec"] = int(time.time() - start_time)

    return result
