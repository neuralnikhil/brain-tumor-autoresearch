"""Config validation with hard bounds to prevent nonsensical experiments."""
import copy

# Hard bounds for all configurable parameters
BOUNDS = {
    "lr": (1e-6, 1e-2),
    "batch_size": (4, 64),
    "epochs": (10, 200),
    "weight_decay": (0.0, 1e-2),
    "img_size": (128, 512),
    "num_workers": (0, 8),
    "model.features": {
        "allowed": [
            [32, 64, 128, 256],
            [64, 128, 256, 512],
            [48, 96, 192, 384],
            [64, 128, 256, 512],
            [32, 64, 128, 256, 512],
        ]
    },
    "model.bottleneck_factor": (1, 4),
    "model.attention_reduction": (2, 8),
    "model.dropout": (0.0, 0.5),
    "loss.type": {"allowed": ["bce_dice", "tversky_dice", "focal_dice", "dice"]},
    "loss.bce_weight": (0.1, 0.9),
    "loss.dice_weight": (0.1, 0.9),
    "loss.tversky_weight": (0.1, 0.9),
    "loss.alpha": (0.1, 0.9),
    "loss.beta": (0.1, 0.9),
    "loss.gamma": (0.5, 5.0),
    "loss.alpha_focal": (0.1, 0.9),
    "optimizer.type": {"allowed": ["adam", "adamw", "sgd"]},
    "optimizer.momentum": (0.8, 0.99),
    "scheduler.type": {"allowed": ["plateau", "cosine", "one_cycle", "none"]},
    "scheduler.factor": (0.1, 0.9),
    "scheduler.patience": (3, 20),
    "scheduler.T_max": (10, 200),
    "augmentation.hflip_prob": (0.0, 1.0),
    "augmentation.vflip_prob": (0.0, 1.0),
    "augmentation.rot90_prob": (0.0, 1.0),
    "augmentation.intensity_prob": (0.0, 0.5),
    "augmentation.noise_prob": (0.0, 0.5),
    "augmentation.noise_std": (0.005, 0.1),
    "augmentation.elastic_prob": (0.0, 0.5),
    "augmentation.elastic_alpha": (5.0, 50.0),
    "augmentation.elastic_sigma": (1.0, 10.0),
    "augmentation.cutout_prob": (0.0, 0.5),
    "augmentation.cutout_size": (8, 64),
    "gradient_clip": (0.0, 10.0),
}


def _get_nested(config, key):
    """Get a value from config using dot-notation key."""
    parts = key.split(".")
    target = config
    for part in parts:
        if isinstance(target, dict) and part in target:
            target = target[part]
        else:
            return None
    return target


def validate_config(config):
    """Validate config against hard bounds.

    Returns:
        (is_valid, errors_list)
    """
    errors = []

    for key, bound in BOUNDS.items():
        value = _get_nested(config, key)
        if value is None:
            continue  # Optional keys are fine to be missing

        if isinstance(bound, tuple):
            low, high = bound
            if not isinstance(value, (int, float)):
                errors.append(f"{key}: expected number, got {type(value).__name__}")
            elif value < low or value > high:
                errors.append(f"{key}: {value} out of bounds [{low}, {high}]")
        elif isinstance(bound, dict) and "allowed" in bound:
            if value not in bound["allowed"]:
                errors.append(f"{key}: {value} not in allowed values {bound['allowed']}")

    # Cross-validations
    loss_type = _get_nested(config, "loss.type")
    if loss_type == "tversky_dice":
        alpha = _get_nested(config, "loss.alpha") or 0.3
        beta = _get_nested(config, "loss.beta") or 0.7
        if abs(alpha + beta - 1.0) > 0.01:
            errors.append(f"loss.alpha ({alpha}) + loss.beta ({beta}) should sum to ~1.0")

    return len(errors) == 0, errors


def clamp_config(config):
    """Clamp config values to within bounds (fix minor violations)."""
    clamped = copy.deepcopy(config)

    for key, bound in BOUNDS.items():
        value = _get_nested(clamped, key)
        if value is None:
            continue

        if isinstance(bound, tuple) and isinstance(value, (int, float)):
            low, high = bound
            clamped_val = max(low, min(high, value))
            if clamped_val != value:
                parts = key.split(".")
                target = clamped
                for part in parts[:-1]:
                    target = target[part]
                target[parts[-1]] = clamped_val

    return clamped
