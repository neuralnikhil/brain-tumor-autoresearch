"""Loss functions for 2D brain tumor segmentation autoresearch.

Extracted from gen_ucsf_2d_training.py with additions.
"""
import torch
import torch.nn as nn


def dice_score(pred, target, threshold=0.5, smooth=1e-6):
    """Compute Dice coefficient for 2D images."""
    pred_bin = (pred > threshold).float()
    intersection = (pred_bin * target).sum(dim=(1, 2, 3))
    union = pred_bin.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice.mean().item()


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        intersection = (pred * target).sum(dim=(1, 2, 3))
        union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, smooth=1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.sigmoid(pred)
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        tp = (pred_flat * target_flat).sum()
        fp = (pred_flat * (1 - target_flat)).sum()
        fn = ((1 - pred_flat) * target_flat).sum()
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return 1 - tversky


class BCEDiceLoss(nn.Module):
    """BCE + Dice combined loss."""

    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, pred, target):
        return self.bce_weight * self.bce(pred, target) + self.dice_weight * self.dice(pred, target)


class TverskyDiceLoss(nn.Module):
    """Tversky + Dice combined loss."""

    def __init__(self, tversky_weight=0.5, dice_weight=0.5, alpha=0.3, beta=0.7):
        super().__init__()
        self.tversky = TverskyLoss(alpha=alpha, beta=beta)
        self.dice = DiceLoss()
        self.tversky_weight = tversky_weight
        self.dice_weight = dice_weight

    def forward(self, pred, target):
        return self.tversky_weight * self.tversky(pred, target) + self.dice_weight * self.dice(pred, target)


class FocalDiceLoss(nn.Module):
    """Focal + Dice combined loss (good for class imbalance)."""

    def __init__(self, focal_weight=0.5, dice_weight=0.5, gamma=2.0, alpha_focal=0.25):
        super().__init__()
        self.dice = DiceLoss()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.gamma = gamma
        self.alpha_focal = alpha_focal

    def forward(self, pred, target):
        # Focal loss
        bce = nn.functional.binary_cross_entropy_with_logits(pred, target, reduction='none')
        p = torch.sigmoid(pred)
        pt = p * target + (1 - p) * (1 - target)
        focal = self.alpha_focal * ((1 - pt) ** self.gamma) * bce
        focal_loss = focal.mean()

        return self.focal_weight * focal_loss + self.dice_weight * self.dice(pred, target)


def build_loss(config):
    """Factory function to build loss from config dict."""
    loss_cfg = config.get("loss", {})
    loss_type = loss_cfg.get("type", "bce_dice")

    if loss_type == "bce_dice":
        return BCEDiceLoss(
            bce_weight=loss_cfg.get("bce_weight", 0.5),
            dice_weight=loss_cfg.get("dice_weight", 0.5),
        )
    elif loss_type == "tversky_dice":
        return TverskyDiceLoss(
            tversky_weight=loss_cfg.get("tversky_weight", 0.5),
            dice_weight=loss_cfg.get("dice_weight", 0.5),
            alpha=loss_cfg.get("alpha", 0.3),
            beta=loss_cfg.get("beta", 0.7),
        )
    elif loss_type == "focal_dice":
        return FocalDiceLoss(
            focal_weight=loss_cfg.get("focal_weight", 0.5),
            dice_weight=loss_cfg.get("dice_weight", 0.5),
            gamma=loss_cfg.get("gamma", 2.0),
            alpha_focal=loss_cfg.get("alpha_focal", 0.25),
        )
    elif loss_type == "dice":
        return DiceLoss()
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
