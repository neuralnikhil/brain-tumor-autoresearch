"""Karpathy-style autoresearch orchestrator: LLM modifies actual code.

The LLM reads model/loss source code, proposes full file rewrites,
system validates (AST + smoke test), git commits, trains, keeps or reverts.

Usage:
    python run_autoresearch.py --max-experiments 50 --max-hours 12
    python run_autoresearch.py --no-llm  # local testing with mock LLM
"""
import os
import sys
import json
import time
import shutil
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.llm_factory import create_vegas_llm_safe, MockLLM
from src.llm_advisor import get_code_modification, apply_config_changes
from src.code_validator import validate_code_changes, smoke_test_model
from src.config_validator import validate_config, clamp_config
from src.experiment_runner import run_training
from src.git_manager import (
    commit_pre_experiment, revert_last_experiment, get_last_commit_hash,
    has_uncommitted_changes
)
from src.results_tracker import load_results, append_result, get_next_id, summarize_config


# Paths
CONFIG_PATH = "config.json"
BASELINE_CONFIG_PATH = "baseline_config.json"
PROGRAM_PATH = "program.md"
MODELS_PATH = "src/models.py"
LOSSES_PATH = "src/losses.py"
BASELINE_MODELS_PATH = "src/baseline_models.py"

MAX_CONSECUTIVE_FAILURES = 5


def load_program():
    """Load the strategy document."""
    if os.path.exists(PROGRAM_PATH):
        with open(PROGRAM_PATH, "r") as f:
            return f.read()
    return "No strategy document found. Explore architecture improvements."


def load_config():
    """Load current config.json."""
    with open(CONFIG_PATH, "r") as f:
        return json.load(f)


def save_config(config):
    """Save config.json."""
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)


def load_source(path):
    """Load a Python source file."""
    with open(path, "r") as f:
        return f.read()


def write_source(path, code):
    """Write a Python source file."""
    with open(path, "w") as f:
        f.write(code)


def reset_to_baseline():
    """Reset models.py and config.json to baseline."""
    if os.path.exists(BASELINE_MODELS_PATH):
        shutil.copy(BASELINE_MODELS_PATH, MODELS_PATH)
        print("[RESET] models.py reset to baseline")
    if os.path.exists(BASELINE_CONFIG_PATH):
        shutil.copy(BASELINE_CONFIG_PATH, CONFIG_PATH)
        print("[RESET] config.json reset to baseline")


def run_loop(args):
    """Main Karpathy-style autoresearch loop."""
    print("=" * 60)
    print("  AUTORESEARCH 2D - Code-Modifying Experiment Loop")
    print("  (Karpathy-style: LLM rewrites model/loss code)")
    print("=" * 60)

    # Load LLM
    if args.no_llm:
        print("[LLM] Using MockLLM for local testing")
        llm = MockLLM()
    else:
        llm = create_vegas_llm_safe(max_tokens=4096)
        if llm is None:
            print("[LLM] No LLM available. Use --no-llm for mock testing.")
            sys.exit(1)

    # Load strategy document
    program_text = load_program()

    # Load existing results
    results_history = load_results()
    best_dice = 0.0
    if results_history:
        improved = [r["val_dice"] for r in results_history if r.get("improved")]
        if improved:
            best_dice = max(improved)
        elif results_history:
            best_dice = max(r["val_dice"] for r in results_history)
    print(f"[INIT] Loaded {len(results_history)} previous experiments, best_dice={best_dice:.4f}")

    # Ensure files exist
    if not os.path.exists(CONFIG_PATH):
        reset_to_baseline()
    if not os.path.exists(MODELS_PATH):
        if os.path.exists(BASELINE_MODELS_PATH):
            shutil.copy(BASELINE_MODELS_PATH, MODELS_PATH)

    # Loop state
    start_time = time.time()
    max_seconds = args.max_hours * 3600
    consecutive_failures = 0
    experiments_run = 0

    while experiments_run < args.max_experiments:
        # Check time limit
        elapsed = time.time() - start_time
        if elapsed > max_seconds:
            print(f"\n[STOP] Time limit reached ({args.max_hours}h)")
            break

        # Check consecutive failures
        if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            print(f"\n[STOP] {MAX_CONSECUTIVE_FAILURES} consecutive failures.")
            print("[RESET] Restoring baseline code...")
            reset_to_baseline()
            consecutive_failures = 0
            # Don't break — try again from baseline
            continue

        experiment_id = get_next_id()
        print(f"\n{'='*60}")
        print(f"  EXPERIMENT #{experiment_id}")
        print(f"  Elapsed: {elapsed/3600:.1f}h | Best: {best_dice:.4f} | Target: 0.9500")
        print(f"{'='*60}")

        # 1. Load current source code (save originals for revert on failure)
        current_models_code = load_source(MODELS_PATH)
        current_losses_code = load_source(LOSSES_PATH)
        current_config = load_config()
        original_config = json.loads(json.dumps(current_config))  # deep copy

        # 2. Ask LLM for code modifications
        print("\n[LLM] Requesting code modification...")
        modification, error = get_code_modification(
            llm, program_text, results_history,
            current_models_code, current_losses_code, best_dice
        )

        if modification is None:
            print(f"[LLM] Failed: {error}")
            consecutive_failures += 1
            continue

        reasoning = modification["reasoning"]
        file_changes = modification["files"]
        config_changes = modification["config_changes"]

        print(f"[LLM] Reasoning: {reasoning}")
        print(f"[LLM] Files to modify: {list(file_changes.keys())}")
        if config_changes:
            print(f"[LLM] Config changes: {config_changes}")

        # 3. Validate syntax (AST parse)
        print("\n[VALIDATE] Checking syntax...")
        all_valid, errors = validate_code_changes(file_changes, os.getcwd())
        if not all_valid:
            print(f"[VALIDATE] FAILED:")
            for e in errors:
                print(f"  - {e}")
            consecutive_failures += 1
            # Log validation failure
            append_result({
                "id": experiment_id,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "val_dice": 0.0,
                "improved": False,
                "reasoning": f"VALIDATION FAILED: {'; '.join(errors)[:150]}",
                "train_loss": 0.0,
                "best_epoch": 0,
                "time_sec": 0,
                "commit": "invalid",
                "config_summary": f"files={list(file_changes.keys())}",
            })
            results_history.append({
                "id": experiment_id, "val_dice": 0.0,
                "improved": False, "reasoning": f"VALIDATION: {errors[0][:100]}"
            })
            experiments_run += 1
            continue

        print("[VALIDATE] Syntax OK")

        # 4. Write files to disk (temporarily)
        for filepath, code in file_changes.items():
            write_source(filepath, code)
            print(f"[WRITE] {filepath} ({len(code)} chars)")

        # Apply optional config changes
        if config_changes:
            current_config = apply_config_changes(current_config, config_changes)
            current_config = clamp_config(current_config)
            is_valid, cfg_errors = validate_config(current_config)
            if not is_valid:
                print(f"[CONFIG] Warning: {cfg_errors} (clamped)")
            save_config(current_config)
            print(f"[CONFIG] Updated config.json")

        # 5. Smoke test (import + dummy forward pass)
        print("\n[SMOKE] Running smoke test...")
        smoke_ok, smoke_err = smoke_test_model(
            os.path.abspath(MODELS_PATH),
            os.path.abspath(LOSSES_PATH),
            json.dumps(current_config),
            timeout=120,
        )

        if not smoke_ok:
            print(f"[SMOKE] FAILED: {smoke_err}")
            # Revert written files to pre-modification state
            write_source(MODELS_PATH, current_models_code)
            write_source(LOSSES_PATH, current_losses_code)
            if config_changes:
                save_config(original_config)
            consecutive_failures += 1
            # Log smoke test failure
            append_result({
                "id": experiment_id,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "val_dice": 0.0,
                "improved": False,
                "reasoning": f"SMOKE TEST FAILED: {smoke_err[:150]}",
                "train_loss": 0.0,
                "best_epoch": 0,
                "time_sec": 0,
                "commit": "smoke_fail",
                "config_summary": f"files={list(file_changes.keys())}",
            })
            results_history.append({
                "id": experiment_id, "val_dice": 0.0,
                "improved": False, "reasoning": f"SMOKE: {smoke_err[:100]}"
            })
            experiments_run += 1
            continue

        print("[SMOKE] Passed - model builds and produces correct output shape")

        # 6. Git commit (snapshot before training)
        commit_pre_experiment(experiment_id, reasoning)
        print(f"[GIT] Committed pre-train snapshot")

        # 7. Run training
        print(f"\n[TRAIN] Starting training ({current_config.get('epochs', 40)} epochs)...")
        result = run_training(CONFIG_PATH, timeout_seconds=args.timeout)

        if not result["success"]:
            print(f"[TRAIN] FAILED: {result['error']}")
            revert_last_experiment()
            print("[GIT] Reverted last commit (training failed)")
            consecutive_failures += 1

            # Log failed experiment
            append_result({
                "id": experiment_id,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "val_dice": 0.0,
                "improved": False,
                "reasoning": f"TRAIN FAILED: {result['error'][:100]} | {reasoning[:50]}",
                "train_loss": 0.0,
                "best_epoch": 0,
                "time_sec": result["time_sec"],
                "commit": "reverted",
                "config_summary": f"files={list(file_changes.keys())}",
            })
            results_history.append({
                "id": experiment_id, "val_dice": 0.0,
                "improved": False,
                "reasoning": f"TRAIN FAILED: {result['error'][:80]}"
            })
            experiments_run += 1
            continue

        # 8. Evaluate result
        val_dice = result["val_dice"]
        improved = val_dice > best_dice
        consecutive_failures = 0

        print(f"\n[RESULT] val_dice={val_dice:.4f} (best={best_dice:.4f}) "
              f"{'IMPROVED!' if improved else 'no improvement'}")

        # 9. Keep or revert
        if improved:
            best_dice = val_dice
            commit_hash = get_last_commit_hash()
            print(f"[GIT] Keeping improvement (commit={commit_hash})")
        else:
            revert_last_experiment()
            commit_hash = "reverted"
            print(f"[GIT] Reverted code (no improvement)")

        # 10. Log result
        result_entry = {
            "id": experiment_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "val_dice": val_dice,
            "improved": improved,
            "reasoning": reasoning[:200],
            "train_loss": result["train_loss"],
            "best_epoch": result["best_epoch"],
            "time_sec": result["time_sec"],
            "commit": commit_hash,
            "config_summary": f"files={list(file_changes.keys())} | {summarize_config(current_config)}",
        }
        append_result(result_entry)
        results_history.append(result_entry)
        experiments_run += 1

        # Check if target reached
        if best_dice >= 0.95:
            print(f"\n{'='*60}")
            print(f"  TARGET REACHED! val_dice={best_dice:.4f} >= 0.95")
            print(f"{'='*60}")
            break

    # Summary
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  AUTORESEARCH COMPLETE")
    print(f"  Experiments: {experiments_run}")
    print(f"  Best Dice: {best_dice:.4f}")
    print(f"  Total Time: {total_time/3600:.1f}h")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description="Autoresearch 2D - Code-Modifying Orchestrator")
    parser.add_argument("--max-experiments", type=int, default=100,
                        help="Maximum number of experiments to run")
    parser.add_argument("--max-hours", type=float, default=24,
                        help="Maximum wall-clock hours")
    parser.add_argument("--timeout", type=int, default=3600,
                        help="Timeout per training run in seconds")
    parser.add_argument("--no-llm", action="store_true",
                        help="Use mock LLM for local testing")
    args = parser.parse_args()

    run_loop(args)


if __name__ == "__main__":
    main()
