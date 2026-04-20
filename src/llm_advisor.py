"""LLM advisor: Karpathy-style code modification.

The LLM reads current model/loss code and proposes full file rewrites
to improve segmentation dice score.
"""
import json
import re
from langchain_core.messages import SystemMessage, HumanMessage


SYSTEM_PROMPT = """You are an ML research engineer specializing in medical image segmentation architectures.
Your goal: modify the model architecture and/or loss function code to improve a 2D brain tumor segmentation system above 95% Dice score.

You will receive:
1. The current src/models.py (model architecture)
2. The current src/losses.py (loss functions)
3. Experiment history showing what worked and what failed
4. A strategy document with constraints

You must output FULL Python file contents for any files you want to modify.

RESPONSE FORMAT (you MUST follow this exactly):

REASONING: <1-3 sentences explaining why this change should improve dice>

FILE: src/models.py
```python
<complete file content — must define build_model(config) function>
```

FILE: src/losses.py
```python
<complete file content — must define build_loss(config) and dice_score(pred, target) functions>
```

CONFIG_CHANGES: <optional JSON dict of non-architecture config tweaks, e.g. {"lr": 5e-5}>

RULES:
1. You MUST output at least one FILE section (models.py or losses.py or both).
2. Each file must be COMPLETE and self-contained (all imports, all classes, all functions).
3. The model MUST accept input shape [B, 2, H, W] and output [B, 1, H, W].
4. The model MUST keep the dual-encoder + cross-modality fusion structure (separate FLAIR and T1c processing).
5. build_model(config) must return the model. build_loss(config) must return the loss criterion.
6. dice_score(pred, target) must return a float (mean Dice over batch).
7. Only use PyTorch (torch, torch.nn, torch.nn.functional). No external libs besides torch.
8. Make ONE meaningful architectural change per iteration — don't change everything at once.
9. Consider: attention mechanisms (SE, CBAM, ECA), decoder improvements (deep supervision, attention gates),
   loss innovations (boundary loss, region-aware), training tricks (auxiliary heads, feature pyramid).
10. If previous experiments show a direction working, explore further in that direction.
"""


def build_human_prompt(program_text, results_history, current_models_code, current_losses_code, best_dice):
    """Build the human message with full code context for the LLM."""
    # Truncate results to last 15 experiments for context window
    recent_results = results_history[-15:] if len(results_history) > 15 else results_history

    results_str = ""
    if recent_results:
        results_str = "EXPERIMENT HISTORY (most recent last):\n"
        for r in recent_results:
            status = "IMPROVED" if r.get("improved") else "REVERTED"
            results_str += (
                f"  Exp#{r['id']}: dice={r['val_dice']:.4f} [{status}] "
                f"- {r.get('reasoning', 'N/A')[:120]}\n"
            )
    else:
        results_str = "No experiments run yet. Start with a small improvement to the baseline.\n"

    prompt = f"""STRATEGY DOCUMENT:
{program_text}

CURRENT BEST DICE: {best_dice:.4f}
TARGET: > 0.9500

{results_str}

CURRENT src/models.py:
```python
{current_models_code}
```

CURRENT src/losses.py:
```python
{current_losses_code}
```

Based on the history and strategy, propose your next code modification.
Remember: output REASONING, then FILE sections with complete Python code, then optional CONFIG_CHANGES.
"""
    return prompt


def parse_code_response(text):
    """Parse LLM response to extract file contents, reasoning, and config changes.

    Returns:
        dict with keys: reasoning, files (dict of path->code), config_changes (dict or None)
        or None on parse failure
    """
    result = {
        "reasoning": "",
        "files": {},
        "config_changes": None,
    }

    # Extract REASONING
    reasoning_match = re.search(r'REASONING:\s*(.+?)(?=\nFILE:|\nCONFIG_CHANGES:|\Z)', text, re.DOTALL)
    if reasoning_match:
        result["reasoning"] = reasoning_match.group(1).strip()

    # Extract FILE sections
    # Pattern: FILE: <path>\n```python\n<code>\n```
    file_pattern = re.compile(
        r'FILE:\s*(src/(?:models|losses)\.py)\s*\n```python\s*\n(.*?)\n```',
        re.DOTALL
    )
    for match in file_pattern.finditer(text):
        filepath = match.group(1)
        code = match.group(2).strip()
        result["files"][filepath] = code

    # If no files found with strict pattern, try relaxed pattern
    if not result["files"]:
        # Try without the specific filename constraint
        relaxed_pattern = re.compile(
            r'FILE:\s*([\w/]+\.py)\s*\n```(?:python)?\s*\n(.*?)\n```',
            re.DOTALL
        )
        for match in relaxed_pattern.finditer(text):
            filepath = match.group(1)
            code = match.group(2).strip()
            # Only accept allowed files
            if filepath in ("src/models.py", "src/losses.py"):
                result["files"][filepath] = code

    # Extract CONFIG_CHANGES (optional)
    config_match = re.search(r'CONFIG_CHANGES:\s*(\{.*?\})', text, re.DOTALL)
    if config_match:
        try:
            result["config_changes"] = json.loads(config_match.group(1))
        except json.JSONDecodeError:
            pass  # Optional field, ignore parse errors

    # Must have at least one file
    if not result["files"]:
        return None

    return result


def apply_config_changes(config, changes):
    """Apply optional config changes dict to config (dot-notation supported)."""
    import copy
    if not changes:
        return config
    new_config = copy.deepcopy(config)
    for key, value in changes.items():
        parts = key.split(".")
        target = new_config
        for part in parts[:-1]:
            if part not in target:
                target[part] = {}
            target = target[part]
        target[parts[-1]] = value
    return new_config


def get_code_modification(llm, program_text, results_history, current_models_code,
                          current_losses_code, best_dice, max_retries=3):
    """Query the LLM for code modifications.

    Returns:
        dict with keys: reasoning, files, config_changes
        or (None, error_msg) on failure
    """
    human_prompt = build_human_prompt(
        program_text, results_history,
        current_models_code, current_losses_code, best_dice
    )
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=human_prompt),
    ]

    for attempt in range(max_retries):
        try:
            response = llm.invoke(messages)
            text = response.content if hasattr(response, 'content') else str(response)

            parsed = parse_code_response(text)
            if parsed is None:
                print(f"  [LLM] Attempt {attempt+1}: Could not parse code from response")
                continue

            if not parsed["reasoning"]:
                parsed["reasoning"] = "LLM did not provide explicit reasoning"

            return parsed, None

        except Exception as e:
            print(f"  [LLM] Attempt {attempt+1} error: {e}")

    return None, "Failed to get valid code modification from LLM after retries"
