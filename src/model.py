import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention: recalibrates channel
    importance (helps the network weigh spectral/temporal channels).

    Cost: negligible params/flops; benefit: consistent segmentation gains
    on multi-spectral imagery.
    """

    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        hidden = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)


class SpatialAttention(nn.Module):
    """CBAM-style spatial attention for skip connections.

    Landslides are tiny (median ~4x4 px). Spatial attention lets the decoder
    amplify encoder features at object locations and suppress uniform
    background/cloud regions before the skip concatenation.
    """

    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size,
                              padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool = torch.max(x, dim=1, keepdim=True)[0]
        attn = self.sigmoid(self.conv(torch.cat([avg_pool, max_pool], dim=1)))
        return x * attn


class DoubleConvBlock(nn.Module):
    """Two Conv -> BN -> ReLU blocks with a residual shortcut and
    channel attention (SE). The 1x1 shortcut lets the block learn a pure
    residual update at every depth level. Reflect padding avoids the
    border artifacts of zero padding on small 128px tiles.
    """

    def __init__(self, in_channels, out_channels, use_se=True, use_dropout=False, p=0.1):
        super(DoubleConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1,
                      padding_mode="reflect", bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1,
                      padding_mode="reflect", bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.se = SEBlock(out_channels) if use_se else nn.Identity()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()
        self.dropout = nn.Dropout2d(p) if use_dropout else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv(x)
        out = self.se(out)
        out = self.dropout(out)
        return self.relu(out + residual)


class ChangeStem(nn.Module):
    """Append explicit change channels to the 42-channel input.

    For the 10 spectral bands and NDVI it adds POST-PRE and LATE-PRE, each with
    the tile's own mean change removed. Season, haze and illumination shift a
    whole tile at once, so the raw difference looks different in every region;
    what is left after centring is change RELATIVE TO THE SURROUNDINGS, which is
    what a landslide is, and it transfers to regions never seen in training.

    Snow in the LATE window is replaced by the POST window first. LATE is one
    single frame, so unlike the PRE/POST medians nothing filters it, and in
    regions with a winter LATE frame (39% snow in Hokkaido) snow hid the scars.
    The z-score statistics needed to recognise snow travel in the checkpoint.
    """

    WINDOW = 14
    BANDS = list(range(10)) + [13]
    EXTRA = 2 * len(BANDS)

    def __init__(self, hide_region=True):
        super().__init__()
        self.hide_region = hide_region
        if hide_region:     # presence in a checkpoint marks this variant
            self.register_buffer("region_hidden", torch.ones(1))
        self.register_buffer("mean", torch.zeros(14))
        self.register_buffer("std", torch.ones(14))

    def set_stats(self, mean, std):
        self.mean.copy_(torch.as_tensor(mean))
        self.std.copy_(torch.as_tensor(std))

    def replace_late_snow(self, x):
        green = x[:, 29:30] * self.std[1] + self.mean[1]    # LATE B03
        swir = x[:, 36:37] * self.std[8] + self.mean[8]     # LATE B11
        ndsi = (green - swir) / (green + swir + 1e-6)
        snow = (ndsi > 0.4) & (green > 1000)
        late = torch.where(snow, x[:, 14:28], x[:, 28:42])
        return torch.cat([x[:, :28], late], dim=1)

    @staticmethod
    def remove_region_cues(x):
        """Drop inputs that identify the region rather than the landslide.

        Mean elevation and the valid-observation fraction separate the training
        regions almost perfectly, so the network could learn "which region is
        this" and fail on new ones. Elevation becomes relief within the tile;
        validity is blanked.
        """
        x = x.clone()
        dem = x[:, [10, 24, 38]]
        x[:, [10, 24, 38]] = 5.0 * (dem - dem.mean(dim=(2, 3), keepdim=True))
        x[:, [12, 26, 40]] = 0.0
        return x

    def forward(self, x):
        x = self.replace_late_snow(x)
        if self.hide_region:
            x = self.remove_region_cues(x)
        pre, post, late = (x[:, w * self.WINDOW:(w + 1) * self.WINDOW][:, self.BANDS]
                           for w in range(3))
        diff = torch.cat([post - pre, late - pre], dim=1)
        diff = diff - diff.mean(dim=(2, 3), keepdim=True)
        return torch.cat([x, diff], dim=1)


def build_from_state(state_dict):
    """Build the CustomUNet variant a checkpoint was trained with.

    Width and the presence of the change stem are both read from the first
    encoder conv, whose weight is (base_filters, encoder_inputs, 3, 3), so old
    and new checkpoints load through the same call.
    """
    filters, inputs = state_dict["down1.conv.0.weight"].shape[:2]
    model = CustomUNet(in_channels=42, out_channels=1, base_filters=int(filters),
                       change_stem=int(inputs) == 42 + ChangeStem.EXTRA,
                       hide_region="stem.region_hidden" in state_dict)
    model.load_state_dict(state_dict)
    return model


class AveragedModels(nn.Module):
    """Average the probabilities of several networks; returns logits."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, x):
        probs = torch.stack([torch.sigmoid(m(x).float()) for m in self.members]).mean(0)
        return torch.logit(probs.clamp(1e-6, 1.0 - 1e-6))


def load_released_model(device, weights_path=None, threshold_path=None):
    """The model as shipped: the main weights plus any ensemble members.

    The threshold JSON names the members, so weights, members and threshold
    always change together. Retraining writes a JSON without members, which
    falls back to the single new model.
    """
    from paths import PATHS, get_latest_threshold_path, get_latest_weights_path
    paths = [weights_path or get_latest_weights_path()]
    threshold_path = threshold_path or get_latest_threshold_path()
    if os.path.exists(threshold_path):
        with open(threshold_path) as f:
            paths += [os.path.join(PATHS.ENSEMBLE_DIR, name)
                      for name in json.load(f).get("ensemble", [])]
    nets = [build_from_state(torch.load(p, map_location="cpu", weights_only=True))
            for p in paths]
    model = nets[0] if len(nets) == 1 else AveragedModels(nets)
    return model.to(device).eval()


class CustomUNet(nn.Module):
    """Custom U-Net built from scratch for segmenting
    multi-spectral satellite imagery.

    3 downsampling levels (bottleneck at 16x16 for 128x128 input)
    instead of 4: most landslide blobs are only ~15 pixels (median
    4x4 px) and a 8x8 bottleneck destroys them completely. Keeping the
    spatial resolution higher lets the decoder reconstruct small blobs.

    Capacity is deliberately modest (64 base filters, ~8.2M params). The 96-filter
    / 18.3M build overfit hard on this dataset: across a 20-epoch run its training
    loss fell 60% while validation IoU DROPPED from 0.192 to 0.167, peaking at
    epoch 1 and never recovering. ~12k tiles at a ~1.5% positive rate with noisy
    hand-drawn polygons cannot support that many parameters.

    Features:
      - SE channel attention in every block
      - residual shortcuts (ResUNet)           -> deeper gradient flow
      - dropout at the bottleneck AND the two coarse decoder levels
      - deep supervision (aux losses on the two coarse decoder levels)
    """

    def __init__(self, in_channels=42, out_channels=1, base_filters=64,
                 deep_supervision=True, prior_prob=0.015, dropout=0.2,
                 change_stem=False, hide_region=True):
        super(CustomUNet, self).__init__()
        self.deep_supervision = deep_supervision
        b = base_filters

        self.stem = ChangeStem(hide_region) if change_stem else nn.Identity()
        if change_stem:
            in_channels = in_channels + ChangeStem.EXTRA

        # --- ENCODER (Downsampling) ---
        self.down1 = DoubleConvBlock(in_channels, b)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.down2 = DoubleConvBlock(b, b * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.down3 = DoubleConvBlock(b * 2, b * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- BOTTLENECK (with dropout against label noise) ---
        self.bottleneck = DoubleConvBlock(b * 4, b * 8, use_dropout=True, p=dropout)

        # --- DECODER (Upsampling) ---
        # The two coarse decoder levels also get dropout. With only ~12k noisy
        # tiles, the decoder was free to memorize individual polygons: training
        # loss fell 60% across 20 epochs while validation IoU went DOWN. Dropout
        # here regularizes the levels with the most parameters.
        self.upconv3 = nn.ConvTranspose2d(b * 8, b * 4, kernel_size=2, stride=2)
        self.up3 = DoubleConvBlock(b * 4 + b * 4, b * 4,
                                   use_dropout=dropout > 0, p=dropout * 0.5)

        self.upconv2 = nn.ConvTranspose2d(b * 4, b * 2, kernel_size=2, stride=2)
        self.up2 = DoubleConvBlock(b * 2 + b * 2, b * 2,
                                   use_dropout=dropout > 0, p=dropout * 0.5)

        self.upconv1 = nn.ConvTranspose2d(b * 2, b, kernel_size=2, stride=2)
        self.up1 = DoubleConvBlock(b + b, b)

        # --- OUTPUT LAYER ---
        self.final_conv = nn.Conv2d(b, out_channels, kernel_size=1)

        # --- DEEP SUPERVISION HEADS (auxiliary losses on coarse levels) ---
        self.aux_conv2 = nn.Conv2d(b * 2, out_channels, kernel_size=1)
        self.aux_conv3 = nn.Conv2d(b * 4, out_channels, kernel_size=1)

        # Spatial attention on the skip connections
        self.skip_att = nn.ModuleList([SpatialAttention() for _ in range(3)])

        # Start predicting the BACKGROUND PRIOR (RetinaNet-style bias init).
        # Zero weight AND zero bias put sigmoid at 0.5 everywhere, i.e. the
        # model claimed every pixel was 50% landslide at step 0 - the opposite
        # of the intended "start predicting background". With pos_weight on
        # top, that produced an enormous, purely destructive first gradient.
        # Zero weights also make dL/d(decoder) vanish through the heads, so
        # the entire network below the 1x1 convs got no gradient at all on the
        # first step. A small random weight plus a prior-logit bias fixes both.
        prior_bias = float(np.log(prior_prob / (1.0 - prior_prob)))
        for head in (self.final_conv, self.aux_conv2, self.aux_conv3):
            nn.init.normal_(head.weight, mean=0.0, std=0.01)
            nn.init.constant_(head.bias, prior_bias)

    def forward(self, x, return_aux=False):
        # 1. Encoder pass
        e1_features = self.down1(self.stem(x))
        p1 = self.pool1(e1_features)

        e2_features = self.down2(p1)
        p2 = self.pool2(e2_features)

        e3_features = self.down3(p2)
        p3 = self.pool3(e3_features)

        # 2. Bottleneck
        b_features = self.bottleneck(p3)

        # 3. Decoder pass with spatial-attended skip connections
        u3 = self.upconv3(b_features)
        merged3 = torch.cat((u3, self.skip_att[0](e3_features)), dim=1)
        d3 = self.up3(merged3)

        u2 = self.upconv2(d3)
        merged2 = torch.cat((u2, self.skip_att[1](e2_features)), dim=1)
        d2 = self.up2(merged2)

        u1 = self.upconv1(d2)
        merged1 = torch.cat((u1, self.skip_att[2](e1_features)), dim=1)
        d1 = self.up1(merged1)

        # 4. Final output is raw logits. The loss applies sigmoid internally;
        # callers must apply sigmoid for probability maps.
        logits = self.final_conv(d1)

        if return_aux and self.deep_supervision:
            aux2 = F.interpolate(self.aux_conv2(d2), scale_factor=2,
                                 mode="bilinear", align_corners=False)
            aux3 = F.interpolate(self.aux_conv3(d3), scale_factor=4,
                                 mode="bilinear", align_corners=False)
            return logits, [aux2, aux3]
        return logits


# --- Quick architecture test ---
if __name__ == "__main__":
    print("Running U-Net architecture check...")

    model = CustomUNet(in_channels=42, out_channels=1)

    fake_satellite_batch = torch.randn(2, 42, 128, 128)
    print(f"Input tensor shape  : {fake_satellite_batch.shape}")

    predicted = model(fake_satellite_batch)
    print(f"Output mask shape   : {predicted.shape}")

    logits, auxs = model(fake_satellite_batch, return_aux=True)
    print(f"Aux shapes          : {[tuple(a.shape) for a in auxs]}")
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Parameter count     : {n_params:.1f}M")

    if predicted.shape[2] == 128 and predicted.shape[3] == 128:
        print("\n------ Model Verification ------")
        print("U-Net compiled and tested successfully.")
        print("Skip connections + SE + residual + deep supervision active.")
        print("Output is raw logits (apply sigmoid for probabilities).")
        print("--------------------------------\n")
    else:
        print("Shape mismatch detected. Check tensor dimensions.")
