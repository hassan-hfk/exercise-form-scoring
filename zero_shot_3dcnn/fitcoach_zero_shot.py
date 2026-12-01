#!/usr/bin/env python3
"""
fitcoach_zero_shot.py

Zero-shot squat / push-up / lunge analysis with Qualcomm's FitCoach 3D CNN
(StridedInflatedEfficientNet trained on QEVD fine-grained fitness labels).
No training: it reads the model's own head and shows, live:
  - which exercise it sees (squat / push-up / lunge / other)
  - form labels for that exercise, grouped into families
    (good form, depth, stance, tempo, faults)
  - a rep count from the model's built-in high/low phase labels
  - framing feedback (fully visible, too far, too close ...)

The 3031 outputs are four separate tasks stacked together, so softmax is
applied within each block, never across all 3031:
    0-2964    main activity / form labels   ("squats - knees over toes" ...)
    2965-3013 rep-counting phases           ("counting - squat_position=low" ...)
    3014-3025 framing / visibility          ("fully_visible", "user_too_far" ...)
    3026-3030 body orientation              ("standing", "lying_sideways" ...)

Usage
    python fitcoach_zero_shot.py path/to/video.mp4
    python fitcoach_zero_shot.py 0                                   # webcam
    python fitcoach_zero_shot.py video.mp4 --exercise squat
    python fitcoach_zero_shot.py video.mp4 --save out.mp4 --csv out.csv

Window keys:  q / Esc = quit,  space = pause / resume

Note: QEVD was filmed from the FRONT (phone/webcam facing the user).
Side-on footage is out of distribution, e.g. a forward lunge seen from the
side tends to be read as a lateral lunge.

Requires: torch, numpy, opencv-python
Weights:  folder "fitness_ally_hypermodel" from the FitCoach v1.0 release
          (efficientnet4Lite_1.8.3.checkpoint + efficientnet4Lite_1.8.3_label2int.json)
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.nn.modules.utils import _triple

# ---------------------------------------------------------------------------
# Backbone
# Adapted from sense / FitCoach (src/vision_modules/sense_backbone).
# MIT License, Copyright (c) 2020 Twenty Billion Neurons GmbH.
# ---------------------------------------------------------------------------


class SteppableConv3dAs2d(nn.Conv2d):
    """Causal temporal conv implemented as a 2D conv over stacked frames.
    Keeps the last frames of the previous call as internal state (the model's memory)."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, **kwargs):
        kernel_size, stride, dilation = _triple(kernel_size), _triple(stride), _triple(dilation)
        super().__init__(in_channels * kernel_size[0], out_channels, kernel_size[1:],
                         stride=stride[1:], dilation=dilation[1:], **kwargs)
        self.kernel_size_temporal = kernel_size[0]
        self.stride_temporal = stride[0]
        self.dilation_temporal = dilation[0]
        self.internal_state = None

    @property
    def temporal_footprint(self):
        effective_kernel = 1 + (self.kernel_size_temporal - 1) * self.dilation_temporal
        return effective_kernel - self.stride_temporal

    def forward(self, x):
        if self.internal_state is None:
            self.internal_state = torch.cat(self.temporal_footprint * [torch.zeros_like(x[0:1])])
        x = torch.cat([self.internal_state, x])
        self.internal_state = x[-self.temporal_footprint:]
        k, n = self.kernel_size_temporal, x.shape[0]
        x = torch.cat([x[o:n - k + o + 1] for o in range(k)], dim=1)
        x = x[torch.arange(0, x.shape[0], self.stride_temporal)]
        return super().forward(x)

    def reset(self):
        self.internal_state = None
        return self

    def train(self, mode=True):
        super().train(mode)
        return self.reset()


class ConvReLU(nn.Sequential):
    def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, groups=1,
                 convlayer=nn.Conv2d, padding=None):
        padding = padding if padding is not None else (kernel_size - 1) // 2
        super().__init__(
            convlayer(in_planes, out_planes, kernel_size, stride, padding=padding, groups=groups),
            nn.ReLU6(inplace=True),
        )


class InvertedResidual(nn.Module):
    def __init__(self, in_planes, out_planes, spatial_kernel_size=3, spatial_stride=1,
                 expand_ratio=1, temporal_shift=False, temporal_stride=False):
        super().__init__()
        hidden_dim = round(in_planes * expand_ratio)
        self.use_residual = spatial_stride == 1 and in_planes == out_planes
        self.temporal_stride = temporal_stride
        layers = []
        if expand_ratio != 1:
            stride = 1 if not temporal_stride else (2, 1, 1)
            if temporal_shift:
                convlayer, kernel_size = SteppableConv3dAs2d, (3, 1, 1)
            else:
                convlayer, kernel_size = nn.Conv2d, 1
            layers.append(ConvReLU(in_planes, hidden_dim, kernel_size=kernel_size, stride=stride,
                                   padding=0, convlayer=convlayer))
        layers.extend([
            ConvReLU(hidden_dim, hidden_dim, kernel_size=spatial_kernel_size,
                     stride=spatial_stride, groups=hidden_dim),
            nn.Conv2d(hidden_dim, out_planes, 1, 1, 0),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv(x)
        if self.use_residual:
            n_out = out.shape[0]
            if self.temporal_stride:
                residual = x[[-1 - 2 * i for i in range(n_out)][::-1]]
            else:
                residual = x[-n_out:]
            out += residual
        return out


class StridedInflatedEfficientNet(nn.Module):
    """Input: [T, 3, 224, 160] frames (T a multiple of 4). Output: [T/4, 1280, 7, 5]."""

    def __init__(self):
        super().__init__()
        IR = InvertedResidual
        self.cnn = nn.Sequential(
            ConvReLU(3, 32, 3, stride=2),
            IR(32, 24, 3, spatial_stride=1),
            IR(24, 32, 3, spatial_stride=2, expand_ratio=6),
            IR(32, 32, 3, spatial_stride=1, expand_ratio=6, temporal_shift=True),
            IR(32, 32, 3, spatial_stride=1, expand_ratio=6),
            IR(32, 32, 3, spatial_stride=1, expand_ratio=6),
            IR(32, 56, 5, spatial_stride=2, expand_ratio=6),
            IR(56, 56, 5, spatial_stride=1, expand_ratio=6, temporal_shift=True, temporal_stride=True),
            IR(56, 56, 5, spatial_stride=1, expand_ratio=6),
            IR(56, 56, 5, spatial_stride=1, expand_ratio=6),
            IR(56, 112, 3, spatial_stride=2, expand_ratio=6),
            IR(112, 112, 3, spatial_stride=1, expand_ratio=6, temporal_shift=True),
            IR(112, 112, 3, spatial_stride=1, expand_ratio=6),
            IR(112, 112, 3, spatial_stride=1, expand_ratio=6),
            IR(112, 112, 3, spatial_stride=1, expand_ratio=6, temporal_shift=True, temporal_stride=True),
            IR(112, 112, 3, spatial_stride=1, expand_ratio=6),
            IR(112, 160, 5, spatial_stride=1, expand_ratio=6),
            IR(160, 160, 5, spatial_stride=1, expand_ratio=6, temporal_shift=True),
            IR(160, 160, 5, spatial_stride=1, expand_ratio=6),
            IR(160, 160, 5, spatial_stride=1, expand_ratio=6),
            IR(160, 160, 5, spatial_stride=1, expand_ratio=6, temporal_shift=True),
            IR(160, 160, 5, spatial_stride=1, expand_ratio=6),
            IR(160, 272, 5, spatial_stride=2, expand_ratio=6),
            IR(272, 272, 5, spatial_stride=1, expand_ratio=6, temporal_shift=True),
            IR(272, 272, 5, spatial_stride=1, expand_ratio=6),
            IR(272, 272, 5, spatial_stride=1, expand_ratio=6, temporal_shift=True),
            IR(272, 272, 5, spatial_stride=1, expand_ratio=6),
            IR(272, 272, 5, spatial_stride=1, expand_ratio=6),
            IR(272, 272, 5, spatial_stride=1, expand_ratio=6),
            IR(272, 272, 5, spatial_stride=1, expand_ratio=6),
            IR(272, 448, 3, spatial_stride=1, expand_ratio=6),
            ConvReLU(448, 1280, 1),
        )

    def forward(self, video):
        return self.cnn(video)


class FitCoachCNN(nn.Module):
    """Backbone + spatial mean + the shipped 3031-way linear head."""

    def __init__(self, num_classes=3031):
        super().__init__()
        self.features = StridedInflatedEfficientNet()
        self.classifier = nn.Linear(1280, num_classes)

    def forward(self, frames):
        fmap = self.features(frames)              # [T/4, 1280, 7, 5], after final ReLU6
        pooled = fmap.mean(dim=-1).mean(dim=-1)   # [T/4, 1280]
        return self.classifier(pooled), pooled


def load_model(ckpt_path, device):
    try:
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except TypeError:  # very old torch without weights_only
        sd = torch.load(ckpt_path, map_location="cpu")
    sd = {k.replace("module.", ""): v for k, v in sd.items()}

    model = FitCoachCNN()
    # Backbone: checkpoint names differ from ours, so map by order and check every shape.
    src = [(k, v) for k, v in sd.items() if k.startswith("features.")]
    dst = model.features.state_dict()
    if len(src) != len(dst):
        sys.exit(f"Checkpoint backbone has {len(src)} tensors, model expects {len(dst)}.")
    mapped = {}
    for (dk, dv), (sk, sv) in zip(dst.items(), src):
        if dv.shape != sv.shape:
            sys.exit(f"Shape mismatch: {dk} {tuple(dv.shape)} vs checkpoint {sk} {tuple(sv.shape)}")
        mapped[dk] = sv
    model.features.load_state_dict(mapped)
    model.classifier.weight.data.copy_(sd["classifier.1.weight"])
    model.classifier.bias.data.copy_(sd["classifier.1.bias"])
    model.to(device).eval()   # eval() also clears the temporal memory
    return model


def reset_memory(model):
    for m in model.modules():
        if isinstance(m, SteppableConv3dAs2d):
            m.reset()


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

# Task blocks inside the 3031 outputs, as (start, end, first label, last label)
TASKS = {
    "main":   (0, 2965, None, None),
    "count":  (2965, 3014, "counting - background", "standing_fire_hydrant_position=low"),
    "vis":    (3014, 3026, "fully_visible", "user_too_far"),
    "orient": (3026, 3031, "standing", "lying_sideways"),
}

GROUPS = {
    "Squat": ["squats"],
    "Push-up": ["pushups", "pushups (on knees)"],
    "Lunge": ["alternating forward lunges", "alternating lateral lunge",
              "lunges (left leg out in front)", "lunges (right leg out in front)",
              "lunges", "lunges stance", "curtsy lunges"],
}
EXERCISE_ARG = {"squat": "Squat", "pushup": "Push-up", "lunge": "Lunge"}

# rep-phase labels per group: (high-position labels, low-position labels)
PHASES = {
    "Squat": (["counting - squat_position=high"], ["counting - squat_position=low"]),
    "Push-up": (["counting - pushup_position=high"], ["counting - pushup_position=low"]),
    "Lunge": (["lunges_position=high", "counting - walking_lunges=high"],
              ["lunges_position=low", "counting - walking_lunges=low"]),
}

FAMILY_RULES = [  # first match wins
    ("good",  r"^(no obvious issue|average|good form)$"),
    ("meta",  r"not visible|starting late|waiting position|^hold$|not moving|in an out of frame|"
              r"hands on hips|hands behind head|leg back$"),
    ("depth", r"shallow|insufficient|^deep$|90 degrees|depth=\d|rom=\d"),
    ("stance", r"narrow|wide|shoulder-width|normal width|^plie$"),
    ("tempo", r"^fast$|too fast|too slow|turnover|normal speed"),
    ("fault", r".*"),
]


def family_of(attr):
    for fam, pat in FAMILY_RULES:
        if re.search(pat, attr):
            return fam
    return "fault"


class LabelSet:
    def __init__(self, label2int_path):
        with open(label2int_path) as f:
            g = json.load(f)["global"]
        self.num_classes = len(g)
        inv = {v: k for k, v in g.items()}
        if self.num_classes != 3031:
            sys.exit(f"Expected 3031 global labels, found {self.num_classes}.")
        for name, (a, b, first, last) in TASKS.items():
            if first and (inv[a] != first or inv[b - 1] != last):
                sys.exit(f"Label file does not match the expected task layout ({name}).")
        self.inv = inv
        self.groups, self.subs, self.csv_cols = {}, {}, []
        for group, exercises in GROUPS.items():
            idx_all, subs = [], {}
            for name, i in g.items():
                if " - " not in name or i >= TASKS["main"][1]:
                    continue
                ex, attr = name.split(" - ", 1)
                if ex in exercises:
                    idx_all.append(i)
                    subs.setdefault(ex, []).append((attr, i, family_of(attr)))
                    self.csv_cols.append((name, i))
            if not idx_all:
                sys.exit(f"No labels found for {group}; is this the right label2int file?")
            self.groups[group] = np.array(sorted(idx_all))
            # sub-exercises that only encode a position (e.g. "lunges - left leg back")
            # count towards detection but are not used for form feedback
            self.subs[group] = {ex: a for ex, a in subs.items() if len(a) > 2}
        self.phase_idx = {grp: ([g[n] for n in hi], [g[n] for n in lo])
                          for grp, (hi, lo) in PHASES.items()}


def to_probs(logits, activation):
    """Softmax within each task block (or plain sigmoid)."""
    lg = logits.astype(np.float64)
    if activation == "sigmoid":
        return 1.0 / (1.0 + np.exp(-lg))
    p = np.empty_like(lg)
    for a, b, _, _ in TASKS.values():
        z = lg[a:b] - lg[a:b].max()
        e = np.exp(z)
        p[a:b] = e / e.sum()
    return p


def summarize(p, labels, activation, forced_group=None):
    """p: [3031] (smoothed) probabilities -> dict for display / logging."""
    if activation == "softmax":
        mass = {gname: float(p[idx].sum()) for gname, idx in labels.groups.items()}
        other = max(0.0, 1.0 - sum(mass.values()))
    else:
        mass = {gname: float(p[idx].max()) for gname, idx in labels.groups.items()}
        other = None
    group = forced_group or max(mass, key=mass.get)

    subs = labels.subs[group]
    sub = max(subs, key=lambda ex: sum(p[i] for _, i, _ in subs[ex]))
    attrs = subs[sub]
    raw = np.array([p[i] for _, i, _ in attrs], dtype=np.float64)
    q = raw / max(raw.sum(), 1e-12) if activation == "softmax" else raw

    fams = {}
    for (attr, _, fam), v in zip(attrs, q):
        fams.setdefault(fam, []).append((attr, float(v)))
    for fam in fams:
        fams[fam].sort(key=lambda t: -t[1])

    depth_score = None
    lv = [(int(m.group(1)), v) for a, v in fams.get("depth", [])
          if (m := re.search(r"(?:depth|rom)=(\d)", a))]
    if lv and sum(v for _, v in lv) > 0:
        depth_score = sum(l * v for l, v in lv) / sum(v for _, v in lv)

    va, vb = TASKS["vis"][:2]
    vi = va + int(np.argmax(p[va:vb]))
    return {"mass": mass, "other": other, "group": group, "sub": sub, "fams": fams,
            "depth_score": depth_score, "framing": (labels.inv[vi], float(p[vi]))}


class RepCounter:
    """Counts a rep each time the model's phase goes low -> high (with hysteresis)."""

    def __init__(self, enter=0.3, smooth=1):   # phase peaks last only 1-2 steps; don't smooth
        self.enter, self.state, self.reps = enter, None, 0
        self.hist = deque(maxlen=smooth)

    def update(self, p_high, p_low):
        self.hist.append((p_high, p_low))
        ph, pl = np.mean(self.hist, axis=0)
        if pl >= self.enter and pl > ph:
            self.state = "low"
        elif ph >= self.enter and ph > pl:
            if self.state == "low":
                self.reps += 1
            self.state = "high"
        return self.reps


# ---------------------------------------------------------------------------
# Video input and preprocessing (matches FitCoach's Hypermodel transforms)
# ---------------------------------------------------------------------------

MODEL_FPS = 16
STEP = 4              # frames per model step (two temporal stride-2 layers)
ASPECT = 1.4          # height / width the model was trained on (portrait)
IN_H, IN_W = 224, 160


def crop_to_aspect(img, aspect=ASPECT):
    h, w = img.shape[:2]
    if h / w > aspect:
        nh = int(w * aspect)
        o = (h - nh) // 2
        return img[o:o + nh]
    if h / w < aspect:
        nw = int(h / aspect)
        o = (w - nw) // 2
        return img[:, o:o + nw]
    return img


def pad_to_aspect(img, aspect=ASPECT):
    """Letterbox with black bars instead of cropping (keeps the whole body in
    landscape videos; QEVD itself contains black-padded rotated videos)."""
    h, w = img.shape[:2]
    if h / w < aspect:
        nh = int(round(w * aspect))
        t = (nh - h) // 2
        return cv2.copyMakeBorder(img, t, nh - h - t, 0, 0, cv2.BORDER_CONSTANT, value=0)
    if h / w > aspect:
        nw = int(round(h / aspect))
        l = (nw - w) // 2
        return cv2.copyMakeBorder(img, 0, 0, l, nw - w - l, cv2.BORDER_CONSTANT, value=0)
    return img


def preprocess(frame_bgr, fit):
    """Returns (model input [1,3,224,160] float32 in 0..1, RGB uint8 224x160 view)."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    mode = fit if fit != "auto" else ("pad" if w > h else "crop")
    rgb = crop_to_aspect(rgb) if mode == "crop" else pad_to_aspect(rgb)
    rgb = cv2.resize(rgb, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
    x = (np.float32(rgb) / 255.0).transpose(2, 0, 1)[None]
    return x, rgb


def file_sampler(cap):
    """Yield (timestamp_s, frame) resampled to 16 fps from a video file."""
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 1 or src_fps > 240:
        src_fps = 30.0
    idx, next_ts = -1, 0.0
    while cap.grab():
        idx += 1
        ts = idx / src_fps
        if ts + 1e-6 < next_ts:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        while ts + 1e-6 >= next_ts:   # repeats frames if the source is below 16 fps
            yield next_ts, frame
            next_ts += 1.0 / MODEL_FPS


def camera_sampler(cap):
    t0, next_ts = time.monotonic(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.monotonic() - t0
        if t + 1e-6 < next_ts:
            continue
        if t - next_ts > 0.5:          # fell behind, resync instead of bursting
            next_ts = t
        yield next_ts, frame
        next_ts += 1.0 / MODEL_FPS


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

DISPLAY_H = 640
PANEL_W = 460
WHITE, GRAY, DIM = (240, 240, 240), (170, 170, 170), (110, 110, 110)
GREEN, RED, AMBER, BLUE = (90, 200, 90), (70, 70, 235), (40, 180, 240), (230, 170, 60)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def text(img, s, x, y, color=WHITE, scale=0.5, thick=1):
    cv2.putText(img, s, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def bar(img, x, y, w, h, v, color):
    v = float(np.clip(v, 0, 1))
    cv2.rectangle(img, (x, y), (x + w, y + h), (60, 60, 60), -1)
    cv2.rectangle(img, (x, y), (x + int(w * v), y + h), color, -1)


def short(s, n=30):
    return s if len(s) <= n else s[:n - 2] + ".."


def draw_panel(summary, reps, phase, thumb_rgb, info, fault_thr, activation):
    p = np.full((DISPLAY_H, PANEL_W, 3), 28, np.uint8)
    text(p, "FitCoach 3D CNN  zero-shot", 14, 28, WHITE, 0.6, 1)
    for k, line in enumerate(info):
        text(p, line, 14, 52 + 18 * k, GRAY, 0.45)

    # what the model actually sees
    th = cv2.cvtColor(cv2.resize(thumb_rgb, (80, 112)), cv2.COLOR_RGB2BGR)
    p[12:124, PANEL_W - 92:PANEL_W - 12] = th
    text(p, "model view", PANEL_W - 92, 138, DIM, 0.38)

    y = 116
    if summary is None:
        text(p, "warming up...", 14, y + 30, AMBER, 0.55)
        return p

    unit = "share of main task" if activation == "softmax" else "max p"
    text(p, f"Exercise ({unit})", 14, y, WHITE, 0.5)
    rows = list(summary["mass"].items())
    if summary["other"] is not None:
        rows.append(("Other", summary["other"]))
    for name, v in rows:
        y += 21
        sel = name == summary["group"]
        text(p, name, 14, y, WHITE if sel else GRAY, 0.48)
        bar(p, 100, y - 12, 220, 13, v, BLUE if sel else DIM)
        text(p, f"{v:.2f}", 330, y, GRAY, 0.45)

    y += 34
    text(p, f"Reps: {reps}", 14, y, GREEN, 0.75, 2)
    text(p, f"phase: {phase or '-'}", 150, y, GRAY, 0.5)
    fr, fv = summary["framing"]
    y += 24
    text(p, f"Framing: {fr} {fv:.2f}", 14, y, GREEN if fr == "fully_visible" else AMBER, 0.45)

    y += 28
    text(p, f"Form for: {short(summary['sub'], 34)}", 14, y, WHITE, 0.5)
    fams = summary["fams"]

    def best_line(label, fam, color):
        nonlocal y
        if fam not in fams:
            return
        attr, v = fams[fam][0]
        y += 21
        text(p, label, 14, y, GRAY, 0.45)
        bar(p, 100, y - 12, 120, 13, v, color)
        text(p, f"{short(attr, 24)} {v:.2f}", 228, y, WHITE, 0.43)

    if "good" in fams:
        y += 21
        v = fams["good"][0][1]
        text(p, "Good form", 14, y, GRAY, 0.45)
        bar(p, 100, y - 12, 120, 13, v, GREEN)
        text(p, f"{v:.2f}", 228, y, WHITE, 0.43)
    best_line("Depth/ROM", "depth", BLUE)
    if summary["depth_score"] is not None:
        y += 19
        text(p, f"   depth score {summary['depth_score']:.1f} / 5", 14, y, GRAY, 0.43)
    best_line("Stance", "stance", BLUE)
    best_line("Tempo", "tempo", BLUE)

    y += 28
    text(p, f"Faults (red >= {fault_thr:.2f})", 14, y, WHITE, 0.5)
    for attr, v in fams.get("fault", [])[:5]:
        y += 21
        if y > DISPLAY_H - 6:
            break
        col = RED if v >= fault_thr else DIM
        bar(p, 14, y - 12, 110, 13, v, col)
        text(p, f"{v:.2f}  {short(attr, 34)}", 132, y, WHITE if v >= fault_thr else GRAY, 0.43)
    return p


def compose(frame_bgr, panel):
    h, w = frame_bgr.shape[:2]
    vw = int(round(w * DISPLAY_H / h))
    vid = cv2.resize(frame_bgr, (vw, DISPLAY_H))
    return np.hstack([vid, panel])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    ap = argparse.ArgumentParser(description="Zero-shot squat/push-up/lunge analysis "
                                             "with the FitCoach 3D CNN.")
    ap.add_argument("video", help="video file path, or a webcam index like 0")
    ap.add_argument("--weights-dir", default="fitness_ally_hypermodel",
                    help="folder with efficientnet4Lite_1.8.3.checkpoint and _label2int.json")
    ap.add_argument("--exercise", choices=["auto", "squat", "pushup", "lunge"], default="auto",
                    help="force which exercise's form labels and rep counter to show "
                         "(default: auto-detect)")
    ap.add_argument("--fit", choices=["auto", "crop", "pad"], default="auto",
                    help="how to reach the model's portrait 1.4 aspect: crop (official), "
                         "pad (letterbox), auto = pad landscape videos, crop portrait ones")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0,
                    help="rotate frames clockwise before inference")
    ap.add_argument("--window", type=int, default=8,
                    help="smoothing window for form labels in model steps (4 = 1 s), default 8")
    ap.add_argument("--activation", choices=["softmax", "sigmoid"], default="softmax",
                    help="softmax within each task block (default) or sigmoid per label")
    ap.add_argument("--fault-threshold", type=float, default=0.15,
                    help="highlight a fault in red when its share is at least this")
    ap.add_argument("--rep-threshold", type=float, default=0.3,
                    help="phase probability needed to enter the low / high position")
    ap.add_argument("--save", help="write the annotated video to this .mp4")
    ap.add_argument("--csv", help="write per-step probabilities of the relevant labels")
    ap.add_argument("--no-display", action="store_true", help="run without a window")
    ap.add_argument("--fast", action="store_true",
                    help="do not throttle to real-time playback speed")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--device", default="auto", help="auto, cpu or cuda")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device

    ckpt = os.path.join(args.weights_dir, "efficientnet4Lite_1.8.3.checkpoint")
    lmap = os.path.join(args.weights_dir, "efficientnet4Lite_1.8.3_label2int.json")
    for f in (ckpt, lmap):
        if not os.path.isfile(f):
            sys.exit(f"Missing {f}. Download and extract the weights first (see the top of this file).")

    labels = LabelSet(lmap)
    model = load_model(ckpt, device)
    forced = EXERCISE_ARG.get(args.exercise)

    is_cam = args.video.isdigit()
    cap = cv2.VideoCapture(int(args.video) if is_cam else args.video)
    if not cap.isOpened():
        sys.exit(f"Could not open {args.video}")
    sampler = camera_sampler(cap) if is_cam else file_sampler(cap)
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Loaded weights on {device}. Source: {args.video} ({src_fps:.1f} fps) -> "
          f"{MODEL_FPS} fps, one prediction every {STEP} frames.")

    rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
           270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(args.rotate)

    csv_f = csv_w = None
    if args.csv:
        csv_f = open(args.csv, "w", newline="")
        csv_w = csv.writer(csv_f)
        phase_cols = [labels.inv[i] for grp in labels.phase_idx.values() for part in grp for i in part]
        csv_w.writerow(["time_s", "step"] + [f"mass_{g}" for g in labels.groups]
                       + [f"reps_{g}" for g in labels.groups] + phase_cols
                       + [name for name, _ in labels.csv_cols])

    counters = {g: RepCounter(args.rep_threshold) for g in labels.groups}
    writer = None
    window = deque(maxlen=max(1, args.window))
    totals = np.zeros(labels.num_classes, np.float64)
    n_steps, buf, summary = 0, [], None
    step_ms = deque(maxlen=20)
    wall0, first = None, True
    show = not args.no_display

    with torch.inference_mode():
        for ts, frame in sampler:
            if rot is not None:
                frame = cv2.rotate(frame, rot)
            x, view = preprocess(frame, args.fit)

            if first:   # fill the temporal memory like FitCoach does (first frame x12)
                reset_memory(model)
                warm = torch.from_numpy(np.concatenate([x] * STEP)).to(device)
                for _ in range(3):
                    model(warm)
                first = False
                wall0 = time.monotonic() - ts

            buf.append(x)
            if len(buf) == STEP:
                t0 = time.perf_counter()
                logits, _ = model(torch.from_numpy(np.concatenate(buf)).to(device))
                step_ms.append((time.perf_counter() - t0) * 1000)
                buf = []
                p = to_probs(logits[0].float().cpu().numpy(), args.activation)
                for grp, (hi, lo) in labels.phase_idx.items():
                    counters[grp].update(float(p[hi].sum()), float(p[lo].sum()))
                window.append(p)
                totals += p
                n_steps += 1
                summary = summarize(np.mean(window, axis=0), labels, args.activation, forced)
                if csv_w:
                    raw = summarize(p, labels, args.activation, forced)
                    csv_w.writerow([f"{ts:.3f}", n_steps]
                                   + [f"{raw['mass'][g]:.5f}" for g in labels.groups]
                                   + [counters[g].reps for g in labels.groups]
                                   + [f"{p[i]:.5f}" for grp in labels.phase_idx.values()
                                      for part in grp for i in part]
                                   + [f"{p[i]:.6f}" for _, i in labels.csv_cols])

            if not (show or args.save):
                continue

            ms = np.mean(step_ms) if step_ms else 0.0
            speed = (STEP * 1000.0 / MODEL_FPS) / ms if ms else 0.0
            mins, secs = divmod(ts, 60)
            info = [f"t {int(mins):02d}:{secs:05.2f}   step {n_steps}   window {args.window}",
                    f"model {ms:.0f} ms/step ({speed:.1f}x real time)",
                    f"fit={args.fit}  act={args.activation}"]
            grp = summary["group"] if summary else None
            reps = counters[grp].reps if grp else 0
            phase = counters[grp].state if grp else None
            panel = draw_panel(summary, reps, phase, view, info, args.fault_threshold, args.activation)
            out = compose(frame, panel)

            if args.save:
                if writer is None:
                    h, w = out.shape[:2]
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                             MODEL_FPS, (w, h))
                writer.write(out)

            if show:
                if not (is_cam or args.fast):
                    delay = wall0 + ts - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                cv2.imshow("FitCoach zero-shot", out)
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    t_pause = time.monotonic()
                    while True:
                        k2 = cv2.waitKey(50) & 0xFF
                        if k2 == ord(" "):
                            break
                        if k2 in (ord("q"), 27):
                            key = k2
                            break
                    wall0 += time.monotonic() - t_pause
                if key in (ord("q"), 27):
                    break

    cap.release()
    if writer:
        writer.release()
    if csv_f:
        csv_f.close()
    if show:
        cv2.destroyAllWindows()

    if n_steps == 0:
        print("No predictions were made (video shorter than 4 sampled frames?).")
        return
    s = summarize(totals / n_steps, labels, args.activation, forced)
    print(f"\n=== Whole-video summary ({n_steps} steps, {n_steps * STEP / MODEL_FPS:.1f} s) ===")
    print("Exercise: " + ", ".join(f"{g} {v:.2f}" for g, v in s["mass"].items())
          + (f", Other {s['other']:.2f}" if s["other"] is not None else ""))
    print(f"Reps ({s['group']}): {counters[s['group']].reps}")
    print(f"Framing: {s['framing'][0]} {s['framing'][1]:.2f}")
    print(f"Form labels for: {s['sub']}")
    for fam in ["good", "depth", "stance", "tempo", "fault", "meta"]:
        if fam in s["fams"]:
            top = ", ".join(f"{a} {v:.2f}" for a, v in s["fams"][fam][:5])
            print(f"  {fam:<6} {top}")
    if s["depth_score"] is not None:
        print(f"  depth score {s['depth_score']:.1f} / 5")
    if args.save:
        print(f"Annotated video: {args.save}")
    if args.csv:
        print(f"Per-step CSV: {args.csv}")


if __name__ == "__main__":
    main()
