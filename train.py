import os
import sys

# Add src/ to the import path so all library modules are importable from root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import json
import time
import csv
import datetime
import random
import argparse
import queue
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from model import CustomUNet, build_from_state, load_released_model
from dataset import NDVI_CHANNEL
from paths import PATHS
from tile_cache import open_or_build_cache


def compute_evaluation_metrics(pred_binary, masks):
    """Calculates semantic segmentation evaluation metrics from tensor intersections."""
    target_binary = masks.float()

    true_positive = torch.sum(pred_binary * target_binary).item()
    false_positive = torch.sum(pred_binary * (1.0 - target_binary)).item()
    false_negative = torch.sum((1.0 - pred_binary) * target_binary).item()
    true_negative = torch.sum((1.0 - pred_binary) * (1.0 - target_binary)).item()
    total_pixels = pred_binary.numel()

    accuracy = (true_positive + true_negative) / (total_pixels + 1e-8)
    precision = true_positive / (true_positive + false_positive + 1e-8)
    recall = true_positive / (true_positive + false_negative + 1e-8)
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-8)
    mean_iou = true_positive / (true_positive + false_positive + false_negative + 1e-8)

    return accuracy, precision, recall, f1_score, mean_iou


class WeightedBCEDiceLoss(nn.Module):
    """Hybrid loss: label-trust-weighted BCE (on logits) + weighted Dice.

    Replaces the previous Focal loss: Focal's gamma=2 actively suppresses
    the gradient of confident predictions, leaving the network uncertain
    everywhere (the tuned threshold ended up at 0.70 and even large
    landslides only reached ~25% IoU). Weighted BCE + Dice lets
    probabilities saturate properly while the per-pixel weights (from
    compute_label_weights) stop the model from memorizing the noisy
    polygon boundaries.
    """

    def __init__(self, pos_weight=10.0, dice_weight=1.5, epsilon=1e-6,
                 label_smoothing=0.05, tversky_weight=0.3, alpha=0.3, beta=0.7):
        super(WeightedBCEDiceLoss, self).__init__()
        self.pos_weight = pos_weight
        self.dice_weight = dice_weight
        self.epsilon = epsilon
        self.label_smoothing = label_smoothing
        self.tversky_weight = tversky_weight
        self.alpha = alpha
        self.beta = beta

    def forward(self, logits, masks, weights):
        # Label smoothing belongs to the BCE term ONLY. The Dice/Tversky terms
        # are region-overlap ratios: smoothing gives all ~16k background pixels
        # a target of 0.025, and at a ~1.5% positive rate that phantom mass
        # (16138 * 0.025 = 403) outweighs the real positives (246 * 0.975 = 240)
        # in the cardinality denominator, so the overlap terms were dominated
        # by background and barely responded to the actual prediction.
        soft_masks = masks
        if self.label_smoothing > 0.0:
            soft_masks = masks * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        bce_loss = nn.functional.binary_cross_entropy_with_logits(
            logits,
            soft_masks,
            weight=weights,
            pos_weight=torch.tensor(self.pos_weight, device=logits.device),
            reduction="mean",
        )
        probs = torch.sigmoid(logits)
        p = probs.view(-1)
        y = masks.view(-1)  # hard targets: region terms must stay exact
        w = weights.view(-1)
        intersection = (w * p * y).sum()
        total_cardinality = (w * p).sum() + (w * y).sum()
        dice_loss = 1.0 - (2.0 * intersection + self.epsilon) / (total_cardinality + self.epsilon)

        # Tversky term (alpha=0.3 penalizes FP, beta=0.7 penalizes FN):
        # precision-leaning complement to the recall-hungry BCE pos_weight.
        tp_tv = (w * p * y).sum()
        fp_tv = (w * p * (1.0 - y)).sum()
        fn_tv = (w * (1.0 - p) * y).sum()
        tversky = (tp_tv + self.epsilon) / (
            tp_tv + self.alpha * fp_tv + self.beta * fn_tv + self.epsilon
        )
        return bce_loss + self.dice_weight * dice_loss + self.tversky_weight * (1.0 - tversky)


def tta_probabilities(model, images, device, n_views=4, scales=(1.0,)):
    """Average probabilities over flips (and optional scales) (test-time
    augmentation).

    n_views=4: identity + h-flip + v-flip + both flips (final metrics).
    n_views=2: identity + h-flip only (cheap per-epoch tracking).
    scales=(0.9, 1.0, 1.1): multi-scale TTA for the final summary; each
    scale is resized, flipped, predicted, and resized back before averaging.
    """
    if n_views == 2:
        flip_sets = [(), (3,)]
    else:
        flip_sets = [(), (3,), (2,), (2, 3)]
    probs = None
    count = 0
    for scale in scales:
        if scale == 1.0:
            view_base = images
        else:
            # Snap to a multiple of 8: the 3-level U-Net concatenates skip
            # connections at 1/2, 1/4 and 1/8 resolution, so any input size
            # that is not divisible by 8 breaks the concat (e.g. 141 -> 57 vs
            # 56). 128*1.1 -> 144, 128*0.9 -> 112.
            size = max(8, round(128 * scale / 8.0) * 8)
            view_base = F.interpolate(images, size=(size, size),
                                      mode="bilinear", align_corners=False)
        for flip_dims in flip_sets:
            view = torch.flip(view_base, dims=list(flip_dims)) if flip_dims else view_base
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(view)
            logits = torch.flip(logits, dims=list(flip_dims)) if flip_dims else logits
            prob = torch.sigmoid(logits.float())
            if scale != 1.0:
                prob = F.interpolate(prob, size=(128, 128), mode="bilinear",
                                     align_corners=False)
            probs = prob if probs is None else probs + prob
            count += 1
    return probs / count


# Window 1 (POST) NDVI inside the flattened 42-channel layout:
# [PRE 0-13 | POST 14-27 | LATE 28-41], NDVI is band 13 of each window.
NDVI_POST_CHANNEL = 27
NDVI_GATE_THRESHOLD = 0.48


def confusion_to_metrics(tp, fp, fn, tn, thresholds, min_recall=0.6,
                         fixed_threshold=None):
    """Metrics at the best-IoU threshold (or at `fixed_threshold`, if given),
    plus the best precision at a recall floor."""
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)
    accuracy = (tp + tn) / (tp + fp + fn + tn + 1e-8)

    best_idx = int(np.argmax(iou)) if fixed_threshold is None \
        else int(np.argmin(np.abs(np.asarray(thresholds) - fixed_threshold)))

    keep = recall >= min_recall
    if keep.any():
        prec_idx = int(np.argmax(precision[keep]))
        prec_thr_idx = int(np.where(keep)[0][prec_idx])
    else:
        prec_thr_idx = best_idx

    return {
        "threshold": float(thresholds[best_idx]),
        "accuracy": float(accuracy[best_idx]),
        "precision": float(precision[best_idx]),
        "recall": float(recall[best_idx]),
        "f1": float(f1[best_idx]),
        "iou": float(iou[best_idx]),
        "precision_at_recall": float(precision[prec_thr_idx]),
        "threshold_at_recall": float(thresholds[prec_thr_idx]),
    }


def evaluate_dataset(model, dataloader, criterion, device, thresholds=None,
                     use_tta=True, tta_views=4, scales=(1.0,),
                     ndvi_gate=True, ndvi_mean=None, ndvi_std=None,
                     min_recall=0.6, fixed_threshold=None):
    """Runs a full evaluation pass and reports metrics at the BEST threshold.

    Because the positive class is tiny, the fixed 0.5 threshold wastes many
    detections. Thresholds are scanned on the validation set and the one
    maximizing IoU is reported (and used at inference time).

    NDVI gate (default ON): predictions are suppressed wherever the
    post-event scene is still vegetated (NDVI >= 0.48) - landslides are bare
    ground, so vegetated detections are almost always cloud/water/regrowth
    false positives. This is the primary metric; ungated numbers are also
    reported for reference.
    """
    if thresholds is None:
        thresholds = np.arange(0.02, 0.98, 0.02)
    num_thresholds = len(thresholds)

    model.eval()
    running_loss = 0.0
    total_batches = max(1, len(dataloader))

    # Confusion matrices for every candidate threshold (gated + raw)
    tp = np.zeros(num_thresholds); fp = np.zeros(num_thresholds)
    fn = np.zeros(num_thresholds); tn = np.zeros(num_thresholds)
    tp_r = np.zeros(num_thresholds); fp_r = np.zeros(num_thresholds)
    fn_r = np.zeros(num_thresholds); tn_r = np.zeros(num_thresholds)

    with torch.no_grad():
        for images, masks, weights in dataloader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            weights = weights.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, masks, weights)
            running_loss += loss.item()

            probs = tta_probabilities(model, images, device, n_views=tta_views,
                                      scales=scales) if use_tta \
                else torch.sigmoid(logits.float())
            target = masks.float()

            gate = None
            if ndvi_gate and ndvi_mean is not None and ndvi_std is not None:
                # Slice as a RANGE to keep the channel dimension. Indexing with
                # a bare int gives (B, H, W), and multiplying that against the
                # (B, 1, H, W) probability map broadcasts to (B, B, H, W) -
                # every image gated by every other image's NDVI. That silently
                # corrupted every gated metric before it started crashing here.
                raw_ndvi = (images[:, NDVI_POST_CHANNEL:NDVI_POST_CHANNEL + 1]
                            * ndvi_std + ndvi_mean)
                gate = (raw_ndvi < NDVI_GATE_THRESHOLD).float()
            probs_g = probs * gate if gate is not None else probs
            if probs_g.shape != probs.shape:
                raise RuntimeError(
                    f"NDVI gate broadcast the probability map: {probs.shape} -> "
                    f"{probs_g.shape}. Gate and probs must share a shape."
                )

            # Vectorized threshold sweep. The previous per-threshold Python
            # loop issued 8 blocking .item() syncs per threshold - 784 GPU
            # stalls per batch on the final 0.01 grid - which dominated the
            # whole evaluation. One (T, N) comparison per map replaces that
            # with 2 transfers, and the arithmetic is identical.
            thr_t = torch.as_tensor(thresholds, device=probs.device,
                                    dtype=probs.dtype).view(-1, 1)
            target_flat = target.reshape(1, -1) > 0.5
            n_pix = target_flat.numel()
            n_pos = int(target_flat.sum().item())
            # Accumulators are unpacked into names: `acc[0] += x` on a tuple is
            # item assignment and raises TypeError, even though the element is
            # a mutable ndarray. `a_tp += x` mutates the array in place.
            for prob_map, (a_tp, a_fp, a_fn, a_tn) in (
                    (probs_g, (tp, fp, fn, tn)),
                    (probs, (tp_r, fp_r, fn_r, tn_r))):
                pred = prob_map.reshape(1, -1) > thr_t       # (T, N) bool
                tp_np = (pred & target_flat).sum(dim=1).cpu().numpy()
                pred_pos_np = pred.sum(dim=1).cpu().numpy()
                fn_np = n_pos - tp_np
                a_tp += tp_np
                a_fp += pred_pos_np - tp_np
                a_fn += fn_np
                a_tn += n_pix - pred_pos_np - fn_np

    metrics = confusion_to_metrics(tp, fp, fn, tn, thresholds, min_recall, fixed_threshold)
    raw = confusion_to_metrics(tp_r, fp_r, fn_r, tn_r, thresholds, min_recall,
                               fixed_threshold)
    metrics.update({
        "loss": running_loss / total_batches,
        "raw_threshold": raw["threshold"],
        "raw_precision": raw["precision"],
        "raw_recall": raw["recall"],
        "raw_f1": raw["f1"],
        "raw_iou": raw["iou"],
    })
    return metrics


def get_event_key(filename, meta):
    info = meta.get(filename.replace(".h5", ""), {})
    if info.get("annotated") and (info.get("event_date") or info.get("ann_id")):
        return (filename.split("_s2_")[0], info.get("event_date") or info.get("ann_id"))
    return None


def build_event_disjoint_split(dataset, val_fraction=0.1, seed=42,
                               pos_fractions=None, max_positive_frac=0.65):
    """Event-disjoint train/validation split.

    Tiles from the SAME landslide event (same region + event date, from the
    raw metadata sidecar) always stay together in one split. Without this,
    overlapping tiles of one large landslide leak into both train and val,
    inflating the reported metrics.

    The validation set is capped at max_positive_frac (65%) positive tiles:
    without the cap, the val set ends up ~95% landslide tiles and threshold
    tuning chases an unrealistically landslide-only world, which pushed the
    tuned threshold down to 0.25 (reckless false-positive explosion).
    Background (unannotated) tiles fill the remainder.
    """
    import json as _json
    metadata_path = PATHS.TILE_METADATA
    meta = {}
    if os.path.exists(metadata_path):
        with open(metadata_path, "r") as jf:
            meta = _json.load(jf)

    files = dataset.file_list
    event_of = {}
    for i, fn in enumerate(files):
        k = get_event_key(fn, meta)
        event_of[i] = k

    events = {}
    for i, k in event_of.items():
        if k is not None:
            events.setdefault(k, []).append(i)

    def is_positive(i):
        return pos_fractions is not None and pos_fractions[i] > 0.001

    rng = random.Random(seed)
    event_ids = list(events.keys())
    rng.shuffle(event_ids)

    target = int(len(files) * val_fraction)
    max_positive = int(target * max_positive_frac) if pos_fractions is not None else target
    val_indices = set()
    positive_count = 0

    # Add whole events first (an event never straddles the split), skipping
    # any event that would push the positive-tile share past the cap.
    for k in event_ids:
        members = events[k]
        n_pos = sum(1 for i in members if is_positive(i))
        if (len(val_indices) + len(members) <= target
                and positive_count + n_pos <= max_positive):
            val_indices.update(members)
            positive_count += n_pos

    # Top up with background (unannotated) tiles, which are always negative
    background = [i for i, k in event_of.items() if k is None]
    rng.shuffle(background)
    for i in background:
        if len(val_indices) >= target:
            break
        val_indices.add(i)

    val_indices = sorted(val_indices)
    val_set = set(val_indices)
    train_indices = [i for i in range(len(files)) if i not in val_set]
    return train_indices, val_indices


def region_of(filename):
    return filename.split("_s2_")[0]


def carve_dev_split(files, train_indices, meta, seed=7, fraction=0.12):
    """Hold a development set out of the TRAINING tiles.

    Epoch selection and the decision threshold used to be chosen on the same
    validation tiles the result was reported on. They are now chosen here, so
    the validation split is only ever used to report.

    The dev set is all of `itogon` (a region the model then never sees, like
    Hokkaido/Thrissur in validation) plus whole events from the multi-event
    regions, plus a contiguous run of tiles from each single-event region.
    """
    rng = random.Random(seed)
    by_region = {}
    for i in train_indices:
        by_region.setdefault(region_of(files[i]), []).append(i)

    dev = []
    for region, members in sorted(by_region.items()):
        if region == "itogon":
            dev += members
            continue
        events = {}
        for i in members:
            events.setdefault(get_event_key(files[i], meta), []).append(i)
        background = events.pop(None, [])
        if len(events) > 5:
            keys = sorted(events)
            rng.shuffle(keys)
            quota = fraction * sum(len(v) for v in events.values())
            taken = 0
            for k in keys:
                if taken >= quota:
                    break
                dev += events[k]
                taken += len(events[k])
            dev += rng.sample(background, int(fraction * len(background)))
        else:
            # File numbers run along the tile grid, so a contiguous block is a
            # contiguous area rather than tiles interleaved with training ones.
            ordered = sorted(members, key=lambda i: int(
                files[i].split("_s2_")[1].split(".")[0]))
            size = int(fraction * len(ordered))
            start = rng.randrange(max(1, len(ordered) - size))
            dev += ordered[start:start + size]
    dev_set = set(dev)
    return [i for i in train_indices if i not in dev_set], sorted(dev_set)


class RegionBalancedSampler:
    """Tile order for one epoch, balanced across regions and never starved.

    Replaces EventGroupedSampler, which gave every EVENT the same draw mass.
    Regions such as Italy are thousands of tiles sharing one event date, while
    Kyrgyzstan has hundreds of single-tile events, so an epoch drew Italy's
    2,859 landslide tiles 29 times in total and Kyrgyzstan's 556 tiles 3,658
    times. Only 2,770 of 12,266 training tiles were visited per epoch.

    Here `positive_share` of draws are landslide tiles. Within the positive and
    negative pools a region is drawn in proportion to sqrt(its tile count), and
    its tiles are dealt from a shuffled deck, so none repeats before the
    region's whole deck has been used. Decks persist across epochs.
    """

    def __init__(self, files, indices, pos_fractions, num_samples,
                 positive_share=0.6, seed=0):
        self.rng = np.random.default_rng(seed)
        self.num_samples = num_samples
        self.positive_share = positive_share
        self.pools = []
        for positive in (True, False):
            regions = {}
            for i in indices:
                if (pos_fractions[i] > 0) == positive:
                    regions.setdefault(region_of(files[i]), []).append(i)
            names = sorted(regions)
            weight = np.sqrt([len(regions[n]) for n in names])
            self.pools.append({"tiles": [np.array(regions[n]) for n in names],
                               "decks": [[] for _ in names],
                               "p": weight / weight.sum()})

    def _deal(self, pool, r):
        if not pool["decks"][r]:
            pool["decks"][r] = self.rng.permutation(pool["tiles"][r]).tolist()
        return pool["decks"][r].pop()

    def epoch(self):
        order = []
        for _ in range(self.num_samples):
            pool = self.pools[0 if self.rng.random() < self.positive_share else 1]
            order.append(self._deal(pool, self.rng.choice(len(pool["p"]), p=pool["p"])))
        return order


def iterate_batches(images, masks, order, batch_size, drop_last=False,
                    threads=4, prefetch=6):
    """Yield (indices, images, masks) CPU tensors, read ahead by threads."""
    chunks = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if drop_last and chunks and len(chunks[-1]) < batch_size:
        chunks.pop()

    def load(chunk):
        x = np.empty((len(chunk),) + images.shape[1:], dtype=np.float16)
        for k, i in enumerate(chunk):
            x[k] = images[i]
        x, y = torch.from_numpy(x), torch.from_numpy(masks[chunk])
        if torch.cuda.is_available():
            x, y = x.pin_memory(), y.pin_memory()
        return chunk, x, y

    pending = queue.Queue(maxsize=prefetch)
    stop = threading.Event()
    with ThreadPoolExecutor(threads) as pool:
        def feed():
            for chunk in chunks:
                if stop.is_set():
                    break
                pending.put(pool.submit(load, chunk))
            pending.put(None)

        feeder = threading.Thread(target=feed, daemon=True)
        feeder.start()
        try:
            while (item := pending.get()) is not None:
                yield item.result()
        finally:
            stop.set()
            while feeder.is_alive():
                try:
                    pending.get(timeout=0.1)
                except queue.Empty:
                    pass


SPECTRAL = [w * 14 + b for w in range(3) for b in range(10)]


def augment_batch(x, y):
    """GPU augmentation on z-scored input. x: (B,42,H,W), y: (B,1,H,W)."""
    b, device = x.size(0), x.device

    # One affine warp per sample: rotation by any angle, flips, 0.8-1.25 scale.
    angle = torch.rand(b, device=device) * 2 * np.pi
    snap = torch.rand(b, device=device) < 0.5       # half stay lossless 90deg turns
    angle = torch.where(snap, torch.round(angle / (np.pi / 2)) * (np.pi / 2), angle)
    scale = torch.where(snap, torch.ones_like(angle),
                        0.8 + 0.45 * torch.rand(b, device=device))
    flip = torch.where(torch.rand(b, device=device) < 0.5, -1.0, 1.0)
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    zero = torch.zeros_like(cos)
    theta = torch.stack([torch.stack([cos * flip, -sin, zero], 1),
                         torch.stack([sin * flip, cos, zero], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection",
                      align_corners=False)
    y = F.grid_sample(y, grid, mode="nearest", padding_mode="reflection",
                      align_corners=False)

    # Hide the LATE window (replace it by POST) in 40% of samples, fully or in
    # smooth patches. LATE is a single unfiltered frame that may show snow or
    # leafless winter, so the network must never depend on it.
    x = x.clone()
    level = torch.rand((b, 1, 1, 1), device=device)
    noise = F.interpolate(torch.rand((b, 1, 5, 5), device=device), size=x.shape[2:],
                          mode="bicubic", align_corners=False)
    hide = ((level < 0.2) | (noise < 0.5)) & (level < 0.4)
    x[:, 28:42] = torch.where(hide, x[:, 14:28], x[:, 28:42])

    # Acquisition jitter: independent gain/bias for every window, plus a small
    # per-band part. NDVI gets a smaller seasonal shift; terrain is left alone.
    spec = x[:, SPECTRAL].view(b, 3, 10, *x.shape[2:])

    def rand(shape, width):
        return (torch.rand(shape, device=device) * 2 - 1) * width
    spec = spec * (1 + rand((b, 3, 1, 1, 1), 0.2) + rand((b, 3, 10, 1, 1), 0.1)) \
        + rand((b, 3, 1, 1, 1), 0.25) + rand((b, 3, 10, 1, 1), 0.1)
    drop = (torch.rand((b, 1, 10, 1, 1), device=device) < 0.03).float()
    spec = spec * (1 - drop) + torch.randn_like(spec) * 0.03
    ndvi = [13, 27, 41]
    x[:, ndvi] = x[:, ndvi] * (1 + rand((b, 3, 1, 1), 0.2)) + rand((b, 3, 1, 1), 0.3)
    x[:, SPECTRAL] = spec.reshape(b, 30, *x.shape[2:])
    return x, y


def label_weights(x, y, ndvi_mean, ndvi_std):
    """GPU version of dataset.compute_label_weights (label-trust weights)."""
    bare = x[:, NDVI_POST_CHANNEL:NDVI_POST_CHANNEL + 1] * ndvi_std + ndvi_mean \
        < NDVI_GATE_THRESHOLD
    w = torch.ones_like(y)
    w[(y > 0) & ~bare] = 0.40
    w[(y == 0) & bare] = 0.65
    return w


N_BINS = 200


@torch.no_grad()
def score_tiles(model, images, masks, indices, device, n_views=4,
                scales=(1.0,), batch_size=32):
    """Per-tile probability histograms: (tiles, 2, N_BINS), [0]=bg, [1]=slide.

    Every threshold metric, for any subset of tiles, follows from these.
    """
    model.eval()
    out = []
    for _, x, y in iterate_batches(images, masks, list(indices), batch_size):
        x = x.to(device, non_blocking=True).float()
        y = y.to(device, non_blocking=True)
        p = tta_probabilities(model, x, device, n_views=n_views, scales=scales)
        b = x.size(0)
        bins = (p.view(b, -1) * N_BINS).long().clamp_(0, N_BINS - 1)
        key = (torch.arange(b, device=device)[:, None] * 2
               + y.view(b, -1).long()) * N_BINS + bins
        out.append(torch.bincount(key.view(-1), minlength=b * 2 * N_BINS)
                   .view(b, 2, N_BINS).cpu().numpy())
    return np.concatenate(out)


def histogram_metrics(hist, threshold=None):
    """Pixel-pooled metrics; the best-IoU threshold is used if none is given."""
    pooled = hist.sum(axis=0).astype(np.float64)
    above = pooled[:, ::-1].cumsum(axis=1)[:, ::-1]     # predicted positive at t
    thresholds = np.arange(N_BINS) / N_BINS
    fp, tp = above
    fn, tn = pooled[1].sum() - tp, pooled[0].sum() - fp
    if threshold is not None:
        k = [int(round(threshold * N_BINS))]
        tp, fp, fn, tn, thresholds = tp[k], fp[k], fn[k], tn[k], thresholds[k]
    return confusion_to_metrics(tp, fp, fn, tn, thresholds)


def average_precision(hist):
    """Threshold-free ranking quality of the pixel probabilities."""
    bg, pos = hist.sum(axis=0).astype(np.float64)[:, ::-1].cumsum(axis=1)
    recall = pos / max(pos[-1], 1)
    precision = pos / np.maximum(pos + bg, 1)
    return float((np.diff(recall, prepend=0.0) * precision).sum())


def format_metrics(m):
    return (f"IoU {m['iou'] * 100:.1f}% | F1 {m['f1'] * 100:.1f}% | "
            f"P {m['precision'] * 100:.1f}% | R {m['recall'] * 100:.1f}% "
            f"@ {m['threshold']:.3f}")


def load_split(files, pos_fractions):
    """Persisted event-disjoint split, so every run reports on the same tiles."""
    if os.path.exists(PATHS.VAL_INDICES):
        with open(PATHS.VAL_INDICES) as f:
            split = json.load(f)
        if split.get("n_files") == len(files):
            return split["train"], split["val"]
    ds_like = type("Files", (), {"file_list": files})
    train, val = build_event_disjoint_split(ds_like, pos_fractions=pos_fractions)
    with open(PATHS.VAL_INDICES, "w") as f:
        json.dump({"n_files": len(files), "train": train, "val": val}, f)
    return train, val


def train_pipeline(epochs=20, batch_size=16, lr=5e-4, pos_weight=2.0,
                   base_filters=64, dropout=0.2, weight_decay=1e-2, patience=6,
                   change_stem=True, trust_weights=False, positive_share=0.6,
                   steps_per_epoch=0, seed=0, final_eval=True, tag="",
                   holdout=(), hide_region=True):
    """Train, select on the dev split, report on the validation split."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    start = time.time()

    dataset, images, masks = open_or_build_cache()
    files = dataset.file_list
    pos_fractions = masks.reshape(len(masks), -1).mean(axis=1)
    with open(PATHS.TILE_METADATA) as f:
        meta = json.load(f)
    train_all, val_idx = load_split(files, pos_fractions)
    if holdout:
        # Transfer experiment: judge on whole regions the model never trains on.
        dev_idx = [i for i in train_all if region_of(files[i]) in holdout]
        train_idx = [i for i in train_all if region_of(files[i]) not in holdout]
        final_eval = False
    else:
        train_idx, dev_idx = carve_dev_split(files, train_all, meta)
    dev_regions = np.array([region_of(files[i]) for i in dev_idx])
    ndvi_mean = float(dataset.norm_mean[NDVI_CHANNEL])
    ndvi_std = float(dataset.norm_std[NDVI_CHANNEL])

    steps = steps_per_epoch or len(train_idx) // batch_size
    sampler = RegionBalancedSampler(files, train_idx, pos_fractions,
                                    steps * batch_size, positive_share, seed)

    model = CustomUNet(42, 1, base_filters=base_filters, dropout=dropout,
                       change_stem=change_stem, hide_region=hide_region)
    if change_stem:
        model.stem.set_stats(dataset.norm_mean, dataset.norm_std)
    model = model.to(device)
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998),
        use_buffers=True)
    criterion = WeightedBCEDiceLoss(pos_weight=pos_weight, label_smoothing=0.0)
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    optimizer = optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=steps * epochs, pct_start=0.1,
        div_factor=10, final_div_factor=100)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    run = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{tag}" if tag else "")
    run_dir = os.path.join(PATHS.TRAINING_RUNS_DIR, run)
    os.makedirs(run_dir, exist_ok=True)
    best_path = os.path.join(run_dir, "best.pth")
    history_path = os.path.join(run_dir, "train_history.csv")
    with open(history_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "dev_ap", "dev_iou", "dev_f1",
                                "dev_precision", "dev_recall", "dev_threshold", "minutes"])

    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Run {run}: {n_params:.1f}M params | train {len(train_idx)} / dev {len(dev_idx)} "
          f"/ val {len(val_idx)} tiles | {epochs} epochs x {steps} steps of {batch_size}\n"
          f"lr {lr:.0e} wd {weight_decay:.0e} pos_weight {pos_weight} "
          f"change_stem {change_stem} trust_weights {trust_weights}", flush=True)

    best_ap, since_best = -1.0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        t0 = time.time()
        for _, x, y in iterate_batches(images, masks, sampler.epoch(), batch_size,
                                       drop_last=True):
            x = x.to(device, non_blocking=True).float()
            y = y.to(device, non_blocking=True).float().unsqueeze(1)
            x, y = augment_batch(x, y)
            w = label_weights(x, y, ndvi_mean, ndvi_std) if trust_weights \
                else torch.ones_like(y)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                logits, aux = model(x, return_aux=True)
            # Loss in fp32: Dice sums over a whole batch overflow fp16.
            loss = criterion(logits.float(), y, w)
            loss = loss + 0.4 * sum(criterion(a.float(), y, w) for a in aux) / len(aux)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update_parameters(model)
            total += loss.detach()
        train_loss = float(total) / steps

        hist = score_tiles(ema.module, images, masks, dev_idx, device, n_views=2)
        dev = histogram_metrics(hist)
        ap = average_precision(hist)
        if holdout:
            print("   held-out AP: " + " | ".join(
                f"{r} {average_precision(hist[dev_regions == r]) * 100:.1f}"
                for r in holdout), flush=True)
        else:
            # Half the selection score is transfer to the never-trained region:
            # familiar regions keep improving long after new ones stop.
            unseen = average_precision(hist[dev_regions == "itogon"])
            print(f"   AP familiar {average_precision(hist[dev_regions != 'itogon']) * 100:.1f}"
                  f" | unseen region {unseen * 100:.1f}", flush=True)
            ap = 0.5 * (average_precision(hist[dev_regions != "itogon"]) + unseen)
        minutes = (time.time() - t0) / 60
        print(f"[{epoch}/{epochs}] loss {train_loss:.3f} | dev AP {ap * 100:.1f} | "
              f"{format_metrics(dev)} | {minutes:.1f} min", flush=True)
        with open(history_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.4f}", f"{ap:.4f}",
                                    f"{dev['iou']:.4f}", f"{dev['f1']:.4f}",
                                    f"{dev['precision']:.4f}", f"{dev['recall']:.4f}",
                                    f"{dev['threshold']:.3f}", f"{minutes:.2f}"])
        if ap > best_ap:
            best_ap, since_best = ap, 0
            torch.save({k: v.cpu() for k, v in ema.module.state_dict().items()}, best_path)
        else:
            since_best += 1
            if patience and since_best >= patience:
                print(f"Early stop: dev AP has not improved for {patience} epochs.")
                break

    print(f"Trained in {(time.time() - start) / 60:.0f} min, best dev AP {best_ap * 100:.1f}")
    if final_eval:
        finalize(best_path, images, masks, files, dev_idx, val_idx, device, run_dir)
    return best_path


def finalize(best_path, images, masks, files, dev_idx, val_idx, device, run_dir):
    """Tune the threshold on dev, report on val, promote if val IoU improves.

    Scoring uses the same 4-view flip TTA as predict.py. The old summary tuned
    its threshold under 12-view multi-scale TTA that inference never ran.
    """
    def score(model, idx):
        return score_tiles(model, images, masks, idx, device)

    candidate = build_from_state(
        torch.load(best_path, map_location="cpu", weights_only=True)).to(device)

    threshold = histogram_metrics(score(candidate, dev_idx))["threshold"]
    hist = score(candidate, val_idx)
    result = histogram_metrics(hist, threshold)
    lines = [f"Validation, threshold from dev : {format_metrics(result)}",
             f"Validation, threshold from val : {format_metrics(histogram_metrics(hist))}"
             "  (old protocol, optimistic)",
             f"Validation average precision   : {average_precision(hist) * 100:.1f}%"]
    regions = np.array([region_of(files[i]) for i in val_idx])
    for r in sorted(set(regions)):
        h = hist[regions == r]
        if h[:, 1].sum():
            lines.append(f"  {r:<15} {format_metrics(histogram_metrics(h, threshold))}")

    promote = True
    if os.path.exists(PATHS.WEIGHTS):
        # The incumbent gets its best possible threshold, so it is not undersold.
        old = histogram_metrics(score(load_released_model(
            device, PATHS.WEIGHTS, PATHS.THRESHOLD_JSON), val_idx))
        lines.append(f"Released model, same tiles     : {format_metrics(old)}")
        promote = result["iou"] > old["iou"]
    if promote:
        for path in (PATHS.WEIGHTS, PATHS.THRESHOLD_JSON):
            if os.path.exists(path):
                base, ext = os.path.splitext(path)
                os.replace(path, f"{base}.prev{ext}")
        shutil.copyfile(best_path, PATHS.WEIGHTS)
        with open(PATHS.THRESHOLD_JSON, "w") as f:
            json.dump({"threshold": round(threshold, 3), "ndvi_gate": False,
                       "ndvi_gate_threshold": NDVI_GATE_THRESHOLD}, f)
        shutil.copyfile(PATHS.NORM_STATS, PATHS.MODEL_NORM_STATS)
        lines.append(f"Promoted to {PATHS.WEIGHTS}")
    else:
        lines.append("Not promoted: the released model is still better.")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(run_dir, "train_summary.txt"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Sen12Landslides U-Net training")
    ap.add_argument("epochs", nargs="?", type=int, default=20)
    ap.add_argument("--epochs", dest="epochs_flag", type=int)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--pos-weight", type=float, default=2.0)
    ap.add_argument("--base-filters", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--patience", type=int, default=6, help="0 disables early stopping")
    ap.add_argument("--positive-share", type=float, default=0.6)
    ap.add_argument("--no-change-stem", action="store_true",
                    help="feed only the 42 raw channels")
    ap.add_argument("--keep-region-cues", action="store_true",
                    help="keep absolute elevation and validity as inputs")
    ap.add_argument("--trust-weights", action="store_true",
                    help="NDVI-based per-pixel label weights (the old default)")
    ap.add_argument("--steps", type=int, default=0, help="steps per epoch (0 = full)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-final-eval", action="store_true",
                    help="dev metrics only: never touch val or the released model")
    ap.add_argument("--tag", default="")
    ap.add_argument("--holdout", nargs="+", default=(), metavar="REGION",
                    help="transfer experiment: exclude these regions from training "
                         "and score on them (never touches val)")
    a = ap.parse_args()
    train_pipeline(epochs=a.epochs_flag or a.epochs, batch_size=a.batch, lr=a.lr,
                   pos_weight=a.pos_weight, base_filters=a.base_filters,
                   dropout=a.dropout, weight_decay=a.weight_decay, patience=a.patience,
                   change_stem=not a.no_change_stem, trust_weights=a.trust_weights,
                   positive_share=a.positive_share, steps_per_epoch=a.steps,
                   seed=a.seed, final_eval=not a.no_final_eval, tag=a.tag,
                   holdout=tuple(a.holdout), hide_region=not a.keep_region_cues)
