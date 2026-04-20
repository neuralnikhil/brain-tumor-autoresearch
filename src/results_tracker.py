"""TSV-based results tracking for autoresearch experiments."""
import os
import csv
import time

RESULTS_FILE = "results.tsv"
FIELDS = [
    "id", "timestamp", "val_dice", "improved", "reasoning",
    "train_loss", "best_epoch", "time_sec", "commit", "config_summary"
]


def load_results(results_path=None):
    """Load results history from TSV file."""
    if results_path is None:
        results_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            RESULTS_FILE
        )

    if not os.path.exists(results_path):
        return []

    results = []
    with open(results_path, "r", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            # Convert types
            row["id"] = int(row["id"])
            row["val_dice"] = float(row["val_dice"])
            row["improved"] = row["improved"].lower() == "true"
            row["train_loss"] = float(row.get("train_loss", 0))
            row["best_epoch"] = int(row.get("best_epoch", 0))
            row["time_sec"] = int(row.get("time_sec", 0))
            results.append(row)

    return results


def append_result(result_dict, results_path=None):
    """Append a single result to the TSV file."""
    if results_path is None:
        results_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            RESULTS_FILE
        )

    file_exists = os.path.exists(results_path)

    with open(results_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, delimiter="\t", extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(result_dict)


def get_next_id(results_path=None):
    """Get the next experiment ID."""
    results = load_results(results_path)
    if not results:
        return 1
    return max(r["id"] for r in results) + 1


def summarize_config(config):
    """Create a short string summary of key config values."""
    parts = []
    parts.append(f"lr={config.get('lr', '?')}")
    parts.append(f"bs={config.get('batch_size', '?')}")

    loss = config.get("loss", {})
    parts.append(f"loss={loss.get('type', '?')}")

    model = config.get("model", {})
    if model.get("dropout", 0) > 0:
        parts.append(f"drop={model['dropout']}")

    opt = config.get("optimizer", {})
    parts.append(f"opt={opt.get('type', 'adam')}")

    sched = config.get("scheduler", {})
    parts.append(f"sched={sched.get('type', 'plateau')}")

    return " | ".join(parts)
