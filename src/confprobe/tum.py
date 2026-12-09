"""TUM RGB-D loading for real-data evaluation of confidence maps."""

from __future__ import annotations

import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


# constants
TARGET_WIDTH = 518
DEPTH_SCALE = 5000.0
TUM_URL = "https://cvg.cit.tum.de/rgbd/dataset/freiburg{n}/rgbd_dataset_freiburg{n}_{name}.tgz"
# Kinect pinhole intrinsics at 640x480 (fx, fy, cx, cy), from the TUM dataset page
INTRINSICS_640 = {
    1: (517.3, 516.5, 318.6, 255.3),
    2: (520.9, 521.0, 325.1, 249.7),
    3: (535.4, 539.2, 320.1, 247.6),
}


# Sequence names, download
def parse_sequence_name(name: str) -> tuple[int, str]:
    n = name.replace("rgbd_dataset_", "")
    for prefix in ("freiburg", "fr"):
        if n.startswith(prefix) and n[len(prefix)].isdigit():
            return int(n[len(prefix)]), n[len(prefix) + 2:]
    raise ValueError(f"cannot parse TUM sequence name {name!r} (expected e.g. 'fr1_desk')")


def sequence_dirname(name: str) -> str:
    k, rest = parse_sequence_name(name)
    return f"rgbd_dataset_freiburg{k}_{rest}"


def download_sequence(name: str, root: str | Path) -> Path:
    """Download and extract one sequence into root."""
    root = Path(root)
    d = root / sequence_dirname(name)
    if (d / "rgb.txt").exists():
        return d
    root.mkdir(parents=True, exist_ok=True)
    k, rest = parse_sequence_name(name)
    url = TUM_URL.format(n=k, name=rest)
    tgz = root / f"{sequence_dirname(name)}.tgz"
    if not tgz.exists():
        urllib.request.urlretrieve(url, tgz)
    with tarfile.open(tgz) as t:
        t.extractall(root)
    tgz.unlink()
    return d


# Parsing and association
def read_list(path: str | Path) -> list[tuple[float, list[str]]]:
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        out.append((float(parts[0]), parts[1:]))
    return out


def associate(a: list[float], b: list[float], max_dt: float = 0.02) -> list[tuple[int, int]]:
    """Greedy one-to-one matching of two timestamp lists by smallest time difference.W"""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) == 0 or len(b) == 0:
        return []
    cand = []
    for i, t in enumerate(a):
        j = int(np.searchsorted(b, t))
        for jj in (j - 1, j):
            if 0 <= jj < len(b) and abs(b[jj] - t) <= max_dt:
                cand.append((abs(b[jj] - t), i, jj))
    cand.sort()
    used_a, used_b, pairs = set(), set(), []
    for _, i, j in cand:
        if i not in used_a and j not in used_b:
            used_a.add(i), used_b.add(j)
            pairs.append((i, j))
    return sorted(pairs)


@dataclass
class TumSequence:
    name: str
    root: Path
    rgb_paths: list[Path]
    depth_paths: list[Path]
    timestamps: np.ndarray
    freiburg: int

    def __len__(self) -> int:
        return len(self.rgb_paths)


def load_sequence(root: str | Path, name: str | None = None, max_dt: float = 0.02) -> TumSequence:
    root = Path(root)
    name = name or root.name
    rgb = read_list(root / "rgb.txt")
    dep = read_list(root / "depth.txt")
    pairs = associate([t for t, _ in rgb], [t for t, _ in dep], max_dt)
    if not pairs:
        raise ValueError(f"no RGB/depth pairs within {max_dt}s in {root}")
    try:
        k = parse_sequence_name(name)[0]
    except ValueError:
        k = 1
    return TumSequence(
        name=name, root=root,
        rgb_paths=[root / rgb[i][1][0] for i, _ in pairs],
        depth_paths=[root / dep[j][1][0] for _, j in pairs],
        timestamps=np.array([rgb[i][0] for i, _ in pairs]),
        freiburg=k,
    )


def select_clips(n_frames: int, n_clips: int, clip_len: int = 8, stride: int = 10) -> list[list[int]]:
    span = (clip_len - 1) * stride + 1
    if n_frames < span:
        return []
    n_fit = min(n_clips, n_frames // span)
    starts = np.linspace(0, n_frames - span, n_fit).round().astype(int) if n_fit > 1 else np.array([0])
    # enforce non-overlap after rounding
    clips, last_end = [], -1
    for s in starts:
        s = max(int(s), last_end + 1)
        if s + span > n_frames:
            break
        clips.append(list(range(s, s + span, stride)))
        last_end = s + span - 1
    return clips


# Image / depth preprocessing
def vggt_size(width: int, height: int) -> tuple[int, int]:
    return TARGET_WIDTH, int(round(height * (TARGET_WIDTH / width) / 14) * 14)


def _crop_offset(new_h: int) -> int:
    return (new_h - TARGET_WIDTH) // 2 if new_h > TARGET_WIDTH else 0


def load_rgb(path: str | Path) -> np.ndarray:
    img = Image.open(path).convert("RGB")
    W, H = vggt_size(*img.size)
    a = np.asarray(img.resize((W, H), Image.Resampling.BICUBIC))
    y0 = _crop_offset(H)
    return a[y0 : y0 + min(H, TARGET_WIDTH)]


def load_depth(path: str | Path) -> np.ndarray:
    raw = np.asarray(Image.open(path), dtype=np.float64) / DEPTH_SCALE
    h, w = raw.shape
    W, H = vggt_size(w, h)
    xs = np.minimum(((np.arange(W) + 0.5) * w / W).astype(int), w - 1)
    ys = np.minimum(((np.arange(H) + 0.5) * h / H).astype(int), h - 1)
    d = raw[ys][:, xs].astype(np.float32)
    y0 = _crop_offset(H)
    return d[y0 : y0 + min(H, TARGET_WIDTH)]


def scaled_intrinsics(freiburg: int, width: int = 640, height: int = 480) -> np.ndarray:
    """Kinect intrinsics mapped to the resized VGGT image."""
    fx, fy, cx, cy = INTRINSICS_640[freiburg]
    W, H = vggt_size(width, height)
    sx, sy = W / width, H / height
    K = np.array([[fx * sx, 0, (cx + 0.5) * sx - 0.5], [0, fy * sy, (cy + 0.5) * sy - 0.5], [0, 0, 1]], np.float32)
    K[1, 2] -= _crop_offset(H)
    return K


def load_clip(seq: TumSequence, frames: list[int]) -> tuple[np.ndarray, np.ndarray]:
    imgs = np.stack([load_rgb(seq.rgb_paths[i]) for i in frames])
    deps = np.stack([load_depth(seq.depth_paths[i]) for i in frames])
    return imgs, deps
