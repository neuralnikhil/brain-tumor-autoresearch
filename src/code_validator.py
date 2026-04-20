"""Code validation for LLM-generated Python files.

AST parsing, import checking, and smoke testing to catch errors before training.
"""
import ast
import os
import sys
import subprocess
import tempfile


def validate_python(code_string):
    """Parse Python code with ast.parse() to check syntax.

    Returns:
        (valid: bool, error_msg: str or None)
    """
    try:
        ast.parse(code_string)
        return True, None
    except SyntaxError as e:
        return False, f"SyntaxError at line {e.lineno}: {e.msg}"


def _find_function_def(tree, func_name):
    """Check if a function is defined at module level."""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return True
    return False


def validate_model_file(code_string):
    """Validate that code defines a build_model function.

    Returns:
        (valid: bool, error_msg: str or None)
    """
    valid, err = validate_python(code_string)
    if not valid:
        return False, err

    tree = ast.parse(code_string)
    if not _find_function_def(tree, "build_model"):
        return False, "Missing required function: build_model(config)"

    return True, None


def validate_loss_file(code_string):
    """Validate that code defines build_loss and dice_score functions.

    Returns:
        (valid: bool, error_msg: str or None)
    """
    valid, err = validate_python(code_string)
    if not valid:
        return False, err

    tree = ast.parse(code_string)
    if not _find_function_def(tree, "build_loss"):
        return False, "Missing required function: build_loss(config)"
    if not _find_function_def(tree, "dice_score"):
        return False, "Missing required function: dice_score(pred, target)"

    return True, None


def smoke_test_model(model_path, loss_path, config_json_str, timeout=60):
    """Run a subprocess that imports the model, creates it, and checks output shape.

    Args:
        model_path: Path to src/models.py
        loss_path: Path to src/losses.py
        config_json_str: JSON string of config dict
        timeout: Max seconds for smoke test

    Returns:
        (success: bool, error_msg: str or None)
    """
    # Write a temporary test script
    test_code = f'''
import sys
import json
import torch
sys.path.insert(0, "{os.path.dirname(os.path.dirname(model_path)).replace(os.sep, '/')}")

# Test model
from src.models import build_model
from src.losses import build_loss, dice_score

config = json.loads("""{config_json_str}""")

# Build model
model = build_model(config)
model.eval()

# Dummy forward pass: [B=2, C=2, H=256, W=256]
x = torch.randn(2, 2, 256, 256)
with torch.no_grad():
    out = model(x)

# Check output shape
assert out.shape == (2, 1, 256, 256), f"Expected (2,1,256,256), got {{out.shape}}"

# Test loss
criterion = build_loss(config)
target = torch.randint(0, 2, (2, 1, 256, 256)).float()
loss = criterion(out, target)
assert loss.dim() == 0, f"Loss should be scalar, got shape {{loss.shape}}"
assert not torch.isnan(loss), "Loss is NaN"

# Test dice_score
pred = torch.sigmoid(out)
d = dice_score(pred, target)
assert isinstance(d, float), f"dice_score should return float, got {{type(d)}}"

print("SMOKE_TEST_PASSED")
'''

    try:
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(test_code)
            test_path = f.name

        result = subprocess.run(
            [sys.executable, test_path],
            capture_output=True, text=True,
            timeout=timeout,
            cwd=os.path.dirname(os.path.dirname(model_path)),
        )

        os.unlink(test_path)

        if result.returncode != 0:
            error = result.stderr.strip().split('\n')[-3:]
            return False, "Smoke test failed: " + " | ".join(error)

        if "SMOKE_TEST_PASSED" in result.stdout:
            return True, None
        else:
            return False, "Smoke test did not produce PASSED output"

    except subprocess.TimeoutExpired:
        try:
            os.unlink(test_path)
        except:
            pass
        return False, f"Smoke test timed out after {timeout}s"
    except Exception as e:
        try:
            os.unlink(test_path)
        except:
            pass
        return False, f"Smoke test error: {e}"


def validate_code_changes(file_changes, project_root):
    """Validate all proposed code changes.

    Args:
        file_changes: dict of {relative_path: code_string}
        project_root: path to autoresearch_2d directory

    Returns:
        (all_valid: bool, errors: list of str)
    """
    errors = []
    allowed_files = {"src/models.py", "src/losses.py"}

    for filepath, code in file_changes.items():
        # Check whitelist
        if filepath not in allowed_files:
            errors.append(f"File '{filepath}' not in allowed whitelist: {allowed_files}")
            continue

        # Validate syntax
        if filepath == "src/models.py":
            valid, err = validate_model_file(code)
        elif filepath == "src/losses.py":
            valid, err = validate_loss_file(code)
        else:
            valid, err = validate_python(code)

        if not valid:
            errors.append(f"{filepath}: {err}")

    return len(errors) == 0, errors
