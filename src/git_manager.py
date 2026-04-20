"""Git-based versioning for code-modifying autoresearch.

Commits all src/ code changes together, reverts entire commits on failure.
"""
import subprocess
import os


def _run_git(cmd, cwd=None):
    """Run a git command and return (success, stdout)."""
    if cwd is None:
        cwd = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        result = subprocess.run(
            ["git"] + cmd,
            capture_output=True, text=True,
            cwd=cwd,
        )
        return result.returncode == 0, result.stdout.strip()
    except Exception as e:
        return False, str(e)


def commit_experiment(experiment_id, val_dice, reasoning, files_changed=None):
    """Commit all modified src/ files + config.json after a successful experiment.

    Args:
        experiment_id: Integer experiment ID
        val_dice: Dice score achieved
        reasoning: Short string explaining the change
        files_changed: List of relative paths changed (optional, stages all src/ if None)
    """
    cwd = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    msg = f"autoresearch exp#{experiment_id}: dice={val_dice:.4f} - {reasoning[:80]}"

    # Stage src/models.py, src/losses.py, and config.json
    if files_changed:
        for f in files_changed:
            _run_git(["add", f], cwd)
    else:
        _run_git(["add", "src/models.py", "src/losses.py", "config.json"], cwd)

    success, _ = _run_git(["commit", "-m", msg], cwd)
    return success


def commit_pre_experiment(experiment_id, reasoning):
    """Commit code changes BEFORE training starts (snapshot for potential revert).

    This ensures we can cleanly revert if training fails or dice drops.
    """
    cwd = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    msg = f"autoresearch exp#{experiment_id} (pre-train): {reasoning[:80]}"

    # Stage all modifiable files
    _run_git(["add", "src/models.py", "src/losses.py", "config.json"], cwd)
    success, _ = _run_git(["commit", "-m", msg], cwd)
    return success


def revert_last_experiment():
    """Revert the last commit entirely (undoes code + config changes).

    Uses git revert HEAD --no-edit for a clean undo that preserves history.
    """
    cwd = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    success, output = _run_git(["revert", "HEAD", "--no-edit"], cwd)
    if not success:
        # If revert fails (e.g., merge conflict), try hard reset
        print(f"[GIT] revert failed, trying reset: {output}")
        success, _ = _run_git(["reset", "--hard", "HEAD~1"], cwd)
    return success


def revert_config(config_path):
    """Revert just config.json to last committed version (legacy, for config-only changes)."""
    cwd = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    success, _ = _run_git(["checkout", "--", config_path], cwd)
    return success


def restore_files_from_commit(commit_hash, files):
    """Restore specific files from a given commit.

    Args:
        commit_hash: Git commit hash to restore from
        files: List of relative file paths
    """
    cwd = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for f in files:
        _run_git(["checkout", commit_hash, "--", f], cwd)


def get_last_commit_hash():
    """Get the current HEAD commit hash (short)."""
    success, output = _run_git(["rev-parse", "--short", "HEAD"])
    return output if success else "unknown"


def get_file_at_commit(filepath, commit_hash):
    """Get content of a file at a specific commit.

    Returns:
        File content string or None on failure
    """
    success, output = _run_git(["show", f"{commit_hash}:{filepath}"])
    return output if success else None


def has_uncommitted_changes():
    """Check if there are uncommitted changes in the working tree."""
    success, output = _run_git(["status", "--porcelain"])
    return bool(output.strip()) if success else False
