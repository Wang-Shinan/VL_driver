"""Visual sampling for SuScape scenes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

CAMERA_NAMES = ["front", "front_right", "front_left", "rear", "rear_left", "rear_right"]


@dataclass
class VisualSample:
    images: list[str]
    frames: list[str] | None = None
    fps: float = 2.0


def build_visual_sample(item: dict, cfg) -> VisualSample:
    image = str(Path(item["image"]).expanduser())
    vision = cfg.data.vision
    mode = str(vision.mode)
    if mode == "single":
        return VisualSample(images=[image], fps=float(vision.fps))
    views = list(vision.get("views", CAMERA_NAMES))
    images = _multiview_images(image, views)
    num_frames = int(vision.get("num_frames", 1))
    if mode in ("video", "multiview_video") or num_frames > 1:
        frames = sample_temporal_frames(image, num_frames, int(vision.get("frame_stride", 1)))
        if mode == "video":
            return VisualSample(images=[], frames=frames, fps=float(vision.fps))
        return VisualSample(images=images, frames=frames, fps=float(vision.fps))
    return VisualSample(images=images, fps=float(vision.fps))


def sample_temporal_frames(anchor_path: str, num_frames: int, stride: int = 1) -> list[str]:
    anchor = Path(anchor_path)
    files = sorted(p for p in anchor.parent.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not files:
        return [str(anchor)]
    try:
        anchor_idx = files.index(anchor)
    except ValueError:
        anchor_idx = min(len(files) - 1, len(files) // 2)
    idxs = [anchor_idx - stride * i for i in range(num_frames - 1, -1, -1)]
    idxs = [max(0, i) for i in idxs]
    return [str(files[i]) for i in idxs]


def _multiview_images(front_path: str, views: list[str]) -> list[str]:
    front = Path(front_path)
    scene_dir = _scene_dir(front)
    front_files = sorted(p for p in front.parent.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}) if front.parent.is_dir() else []
    try:
        anchor_idx = front_files.index(front)
    except ValueError:
        anchor_idx = min(7, len(front_files) - 1) if front_files else 0
    images: list[str | None] = []
    for view in views:
        cam_dir = scene_dir / "camera" / view
        files = sorted(p for p in cam_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}) if cam_dir.is_dir() else []
        same_timestamp = cam_dir / front.name
        if same_timestamp.exists():
            images.append(str(same_timestamp))
        elif files:
            images.append(str(files[min(anchor_idx, len(files) - 1)]))
        else:
            images.append(None)
    valid = [p for p in images if p]
    if not valid:
        return [str(front)]
    return [p or valid[min(i, len(valid) - 1)] for i, p in enumerate(images)]


def _scene_dir(path: Path) -> Path:
    parts = path.parts
    if "camera" in parts:
        return Path(*parts[: parts.index("camera")])
    return path.parent.parent.parent
