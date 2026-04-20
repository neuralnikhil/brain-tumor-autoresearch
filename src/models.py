"""DCA-UNet model with configurable architecture for autoresearch experiments.

Extracted from predicted_mask.py / gen_ucsf_2d_training.py with added configurability.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalityAttentionFusion2D_BN(nn.Module):
    """2D Cross-modality attention + heterogeneity-guided spatial fusion (BatchNorm)."""

    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 8)

        self.cross_attn_t1 = nn.Sequential(
            nn.Conv2d(channels * 2, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1),
            nn.Sigmoid()
        )
        self.cross_attn_fl = nn.Sequential(
            nn.Conv2d(channels * 2, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1),
            nn.Sigmoid()
        )
        self.gate_t1 = nn.Conv2d(channels, 1, 1)
        self.gate_fl = nn.Conv2d(channels, 1, 1)
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, f_t1, f_fl):
        concat = torch.cat([f_t1, f_fl], dim=1)
        f_t1_att = f_t1 * self.cross_attn_t1(concat)
        f_fl_att = f_fl * self.cross_attn_fl(concat)
        w_t1 = self.gate_t1(f_t1_att)
        w_fl = self.gate_fl(f_fl_att)
        weights = torch.softmax(torch.cat([w_t1, w_fl], dim=1), dim=1)
        fused = weights[:, 0:1] * f_t1_att + weights[:, 1:2] * f_fl_att
        return self.refine(fused)


class DoubleConv2D(nn.Module):
    """Double 3x3 convolution with BatchNorm, ReLU, and optional dropout."""

    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        layers += [
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation block."""

    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class DCAUNet(nn.Module):
    """Dual-encoder Cross-Attention 2D U-Net with standard skip connections.

    Input:  [B, 2, H, W]  - channel 0 = FLAIR, channel 1 = T1c
    Output: [B, 1, H, W]  - binary tumor segmentation logits
    """

    def __init__(self, in_channels=2, out_channels=1, features=None,
                 bottleneck_factor=2, attention_reduction=4, dropout=0.0, se_reduction=16):
        super().__init__()
        if features is None:
            features = [64, 128, 256, 512]
        self.features = features
        self.bottleneck_channels = features[-1] * bottleneck_factor
        self.se_reduction = se_reduction

        # Dual 2D Encoders
        self.enc_t1 = nn.ModuleList()
        self.enc_fl = nn.ModuleList()
        self.pools = nn.ModuleList()
        self.enc_se = nn.ModuleList()  # SE blocks for encoder
        for i, f in enumerate(features):
            in_ch = 1 if i == 0 else features[i - 1]
            drop = dropout if i >= 2 else 0.0
            self.enc_t1.append(DoubleConv2D(in_ch, f, drop))
            self.enc_fl.append(DoubleConv2D(in_ch, f, drop))
            self.pools.append(nn.MaxPool2d(2))
            self.enc_se.append(SEBlock(f, self.se_reduction))

        # Dual Bottlenecks
        self.bottleneck_t1 = DoubleConv2D(features[-1], self.bottleneck_channels, dropout)
        self.bottleneck_fl = DoubleConv2D(features[-1], self.bottleneck_channels, dropout)

        # Cross-Modality Fusion at each level + bottleneck
        self.cross_fusion_enc = nn.ModuleList([
            CrossModalityAttentionFusion2D_BN(f, attention_reduction) for f in features
        ])
        self.cross_fusion_bn = CrossModalityAttentionFusion2D_BN(
            self.bottleneck_channels, attention_reduction
        )

        # Decoder
        self.ups = nn.ModuleList()
        self.dec_convs = nn.ModuleList()
        self.dec_se = nn.ModuleList()  # SE blocks for decoder
        for i, f in enumerate(reversed(features)):
            up_in = self.bottleneck_channels if i == 0 else features[len(features) - i]
            self.ups.append(nn.ConvTranspose2d(up_in, f, kernel_size=2, stride=2))
            self.dec_convs.append(DoubleConv2D(f * 2, f))
            self.dec_se.append(SEBlock(f, self.se_reduction))  # Add SE block to decoder

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        flair_input = x[:, 0:1]
        t1c_input = x[:, 1:2]

        fused_skips = []
        t1, fl = t1c_input, flair_input

        for i in range(len(self.features)):
            t1 = self.enc_t1[i](t1)
            fl = self.enc_fl[i](fl)
            t1 = self.enc_se[i](t1)  # Apply SE block
            fl = self.enc_se[i](fl)  # Apply SE block
            fused = self.cross_fusion_enc[i](t1, fl)
            fused_skips.append(fused)
            t1 = self.pools[i](t1)
            fl = self.pools[i](fl)

        t1 = self.bottleneck_t1(t1)
        fl = self.bottleneck_fl(fl)
        x = self.cross_fusion_bn(t1, fl)

        fused_skips = fused_skips[::-1]
        for i in range(len(self.ups)):
            x = self.ups[i](x)
            skip = fused_skips[i]
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=True)
            x = torch.cat([skip, x], dim=1)
            x = self.dec_convs[i](x)
            x = self.dec_se[i](x)  # Apply SE block to decoder

        return self.final_conv(x)


def build_model(config):
    """Factory function to build model from config dict."""
    model_cfg = config.get("model", {})
    features = model_cfg.get("features", [64, 128, 256, 512])
    bottleneck_factor = model_cfg.get("bottleneck_factor", 2)
    attention_reduction = model_cfg.get("attention_reduction", 4)
    dropout = model_cfg.get("dropout", 0.0)
    se_reduction = model_cfg.get("se_reduction", 16)

    model = DCAUNet(
        in_channels=2,
        out_channels=1,
        features=features,
        bottleneck_factor=bottleneck_factor,
        attention_reduction=attention_reduction,
        dropout=dropout,
        se_reduction=se_reduction
    )
    return model