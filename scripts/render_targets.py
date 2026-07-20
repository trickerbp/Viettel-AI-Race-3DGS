#!/usr/bin/env python3
"""Render organizer target poses from a trained Graphdeco 3DGS model."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def latest_iteration(model_dir: Path) -> int:
    values = []
    for path in (model_dir / "point_cloud").glob("iteration_*"):
        try:
            values.append(int(path.name.rsplit("_", 1)[1]))
        except (IndexError, ValueError):
            pass
    if not values:
        raise FileNotFoundError(f"No saved point cloud in {model_dir}")
    return max(values)


def frame_index(name: str) -> int | None:
    numbers = re.findall(r"\d+", Path(name).stem)
    return int(numbers[-1]) if numbers else None


class ExposureInterpolator:
    def __init__(self, model_dir: Path):
        exposure_path = model_dir / "exposure.json"
        if not exposure_path.is_file():
            raise FileNotFoundError(f"Exposure file not found: {exposure_path}")
        raw = json.loads(exposure_path.read_text(encoding="utf-8"))
        self.items = sorted(
            (index, name, np.asarray(matrix, dtype=np.float32))
            for name, matrix in raw.items()
            if (index := frame_index(name)) is not None
        )
        if not self.items:
            raise ValueError(f"No sequence-like image names in {exposure_path}")

    def matrix(self, target_name: str) -> np.ndarray:
        target = frame_index(target_name)
        if target is None:
            return np.eye(4, dtype=np.float32)[:3]
        before = max((item for item in self.items if item[0] <= target), default=self.items[0])
        after = min((item for item in self.items if item[0] >= target), default=self.items[-1])
        if before[0] == after[0]:
            return before[2]
        alpha = (target - before[0]) / (after[0] - before[0])
        return (1.0 - alpha) * before[2] + alpha * after[2]


class RadialRedistorter:
    """Map renders from the pinhole training domain back to SIMPLE_RADIAL."""

    def __init__(self, metadata_path: Path):
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if self.metadata.get("model") != "SIMPLE_RADIAL":
            raise ValueError(f"Unsupported distortion model in {metadata_path}")
        self.k1 = float(self.metadata["k1"])
        self.fx = float(self.metadata["fx"])
        self.fy = float(self.metadata.get("fy", self.fx))
        self.cx = float(self.metadata["cx"])
        self.cy = float(self.metadata["cy"])
        self._maps: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def _map(self, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        key = (width, height)
        if key not in self._maps:
            camera = np.asarray(
                [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            # For every output (distorted) pixel, sample the corresponding
            # undistorted image coordinate.  This is the inverse of cv2.undistort.
            grid_x, grid_y = np.meshgrid(
                np.arange(width, dtype=np.float32),
                np.arange(height, dtype=np.float32),
            )
            points = np.stack([grid_x, grid_y], axis=-1).reshape(-1, 1, 2)
            undistorted = cv2.undistortPoints(
                points,
                camera,
                np.asarray([self.k1, 0.0, 0.0, 0.0], dtype=np.float64),
                P=camera,
            ).reshape(height, width, 2)
            self._maps[key] = (undistorted[..., 0].astype(np.float32), undistorted[..., 1].astype(np.float32))
        return self._maps[key]

    def apply(self, pixels: np.ndarray) -> np.ndarray:
        height, width = pixels.shape[:2]
        map_x, map_y = self._map(width, height)
        return cv2.remap(
            pixels,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )


def output_name(image_name: str, force_png: bool) -> str:
    path = Path(image_name)
    return f"{path.stem}.png" if force_png else path.name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gaussian-repo", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--force-png", action="store_true", help="Change output suffix to .png")
    parser.add_argument("--exposure", choices=["none", "sequence-linear"], default="none")
    parser.add_argument("--blend-dir", type=Path, default=None, help="Optional RIFE/warping candidates")
    parser.add_argument("--blend-weight", type=float, default=0.0, help="Candidate weight in [0,1]")
    parser.add_argument(
        "--distortion-json",
        type=Path,
        default=None,
        help="SIMPLE_RADIAL metadata; if omitted, read source/distortion.json from run_manifest.json",
    )
    parser.add_argument("--supersample", type=int, choices=[1, 2], default=1)
    background_group = parser.add_mutually_exclusive_group()
    background_group.add_argument("--white-background", dest="white_background", action="store_true")
    background_group.add_argument("--black-background", dest="white_background", action="store_false")
    parser.set_defaults(white_background=None)
    args = parser.parse_args()
    if not 0.0 <= args.blend_weight <= 1.0:
        raise SystemExit("--blend-weight must be between 0 and 1")

    gaussian_repo = args.gaussian_repo.resolve()
    sys.path.insert(0, str(gaussian_repo))
    from gaussian_renderer import render
    from scene import GaussianModel
    from scene.cameras import MiniCam
    from utils.graphics_utils import focal2fov, getProjectionMatrix, getWorld2View2

    try:
        from diff_gaussian_rasterization import SparseGaussianAdam  # noqa: F401
        separate_sh = True
    except ImportError:
        separate_sh = False

    iteration = latest_iteration(args.model_dir) if args.iteration < 0 else args.iteration
    point_cloud = args.model_dir / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
    gaussians = GaussianModel(3)
    gaussians.load_ply(str(point_cloud), use_train_test_exp=False)
    pipeline = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False, antialiasing=True)
    white_background = args.white_background
    if white_background is None:
        run_manifest = args.model_dir / "run_manifest.json"
        if run_manifest.exists():
            train_command = json.loads(run_manifest.read_text(encoding="utf-8")).get("command", [])
            white_background = "--white_background" in train_command
        else:
            white_background = False
    background = torch.tensor(
        [1.0, 1.0, 1.0] if white_background else [0.0, 0.0, 0.0],
        dtype=torch.float32,
        device="cuda",
    )
    exposure = ExposureInterpolator(args.model_dir) if args.exposure == "sequence-linear" else None
    distortion_path = args.distortion_json
    if distortion_path is None:
        run_manifest = args.model_dir / "run_manifest.json"
        if run_manifest.exists():
            source = Path(json.loads(run_manifest.read_text(encoding="utf-8")).get("source", ""))
            candidate = source / "distortion.json"
            if candidate.exists():
                distortion_path = candidate
    redistorter = RadialRedistorter(distortion_path) if distortion_path and distortion_path.exists() else None

    with args.poses.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"image_name", "qw", "qx", "qy", "qz", "tx", "ty", "tz", "fx", "fy", "width", "height"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Invalid target CSV. Required columns: {sorted(required)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    with torch.inference_mode():
        for index, row in enumerate(rows, start=1):
            width, height = int(float(row["width"])), int(float(row["height"]))
            render_width, render_height = width * args.supersample, height * args.supersample
            qvec = np.array([float(row[key]) for key in ("qw", "qx", "qy", "qz")])
            qvec /= np.linalg.norm(qvec)
            # Graphdeco stores R as camera-to-world rotation and transposes it in getWorld2View2.
            R = qvec2rotmat(qvec).T
            T = np.array([float(row[key]) for key in ("tx", "ty", "tz")], dtype=np.float64)
            fovx = focal2fov(float(row["fx"]), width)
            fovy = focal2fov(float(row["fy"]), height)
            znear, zfar = 0.01, 100.0
            world_view = torch.tensor(getWorld2View2(R, T), dtype=torch.float32, device="cuda").T
            projection = getProjectionMatrix(znear=znear, zfar=zfar, fovX=fovx, fovY=fovy).T.cuda()
            full_projection = world_view.unsqueeze(0).bmm(projection.unsqueeze(0)).squeeze(0)
            camera = MiniCam(render_width, render_height, fovy, fovx, znear, zfar, world_view, full_projection)
            image = render(
                camera,
                gaussians,
                pipeline,
                background,
                use_trained_exp=False,
                separate_sh=separate_sh,
            )["render"]
            if args.supersample > 1:
                image = F.interpolate(
                    image.unsqueeze(0),
                    size=(height, width),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                ).squeeze(0)
            if exposure is not None:
                matrix = torch.as_tensor(exposure.matrix(row["image_name"]), device=image.device)
                image = torch.matmul(image.permute(1, 2, 0), matrix[:3, :3]).permute(2, 0, 1)
                image = image + matrix[:3, 3, None, None]
            if redistorter is not None:
                # Final test RGBs remain in the original radial domain.  Convert
                # 3DGS pixels before blending any original-domain candidate.
                rendered_pixels = (
                    image.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
                )
                rendered_pixels = redistorter.apply(rendered_pixels)
                image = torch.from_numpy(rendered_pixels).permute(2, 0, 1).float().div(255.0).to("cuda")
            output_name_value = output_name(row["image_name"], args.force_png)
            if args.blend_dir is not None and args.blend_weight > 0:
                candidate_path = args.blend_dir / output_name_value
                if not candidate_path.exists():
                    # RIFE candidates may have been generated before a suffix policy
                    # was chosen for the final submission.
                    original_path = args.blend_dir / Path(row["image_name"]).name
                    stem_path = args.blend_dir / f"{Path(row['image_name']).stem}.png"
                    candidate_path = next((path for path in (original_path, stem_path) if path.exists()), candidate_path)
                if candidate_path.exists():
                    candidate = Image.open(candidate_path).convert("RGB")
                    if candidate.size != (width, height):
                        candidate = candidate.resize((width, height), Image.Resampling.LANCZOS)
                    candidate_tensor = torch.from_numpy(np.asarray(candidate, dtype=np.float32) / 255.0).permute(2, 0, 1).to(image.device)
                    image = image * (1.0 - args.blend_weight) + candidate_tensor * args.blend_weight
                else:
                    print(f"[blend] missing candidate: {candidate_path}")
            pixels = (image.clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).cpu().numpy())
            filename = output_name_value
            destination = args.output_dir / filename
            # PNG payload avoids JPEG losses even when exact organizer filenames use .JPG.
            Image.fromarray(pixels, mode="RGB").save(destination, format="PNG")
            manifest.append({"image_name": row["image_name"], "output": filename, "width": width, "height": height})
            print(f"[{index:03d}/{len(rows):03d}] {destination.name}")

    (args.output_dir / "_render_manifest.json").write_text(
        json.dumps({"iteration": iteration, "supersample": args.supersample, "images": manifest}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
