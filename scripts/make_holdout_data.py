#!/usr/bin/env python3
"""Build leakage-free interpolation inputs for Graphdeco's LLFF holdout."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colmap_io import Camera, iter_images_binary, read_cameras_binary


FIELDS = [
    "image_name",
    "qw",
    "qx",
    "qy",
    "qz",
    "tx",
    "ty",
    "tz",
    "fx",
    "fy",
    "cx",
    "cy",
    "width",
    "height",
]


def intrinsics(camera: Camera) -> tuple[float, float, float, float]:
    if camera.model == "SIMPLE_PINHOLE":
        focal, cx, cy = map(float, camera.params)
        return focal, focal, cx, cy
    if camera.model == "PINHOLE":
        fx, fy, cx, cy = map(float, camera.params)
        return fx, fy, cx, cy
    raise ValueError(f"Holdout scene must be pinhole, received {camera.model}")


def link_file(source: Path, destination: Path) -> str:
    if destination.exists() or destination.is_symlink():
        return "existing"
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
        return "hardlink"
    except OSError:
        try:
            destination.symlink_to(source.resolve())
            return "symlink"
        except OSError:
            shutil.copy2(source, destination)
            return "copy"


def build_scene(scene: Path, output: Path, holdout_every: int) -> dict:
    records = sorted(iter_images_binary(scene / "sparse" / "0" / "images.bin"), key=lambda item: item.name)
    cameras = read_cameras_binary(scene / "sparse" / "0" / "cameras.bin")
    holdout = [record for index, record in enumerate(records) if index % holdout_every == 0]
    holdout_names = {record.name for record in holdout}
    train = [record for record in records if record.name not in holdout_names]

    image_source = scene / "images"
    train_dir = output / "train_images"
    train_dir.mkdir(parents=True, exist_ok=True)
    expected_train = {record.name for record in train}
    stale = {path.name for path in train_dir.iterdir() if path.is_file()} - expected_train
    if stale:
        raise RuntimeError(
            f"{output}: stale files could leak holdout images ({sorted(stale)[:5]}). "
            "Use a new output directory."
        )
    modes = set()
    for record in train:
        source = image_source / record.name
        if not source.is_file():
            raise FileNotFoundError(source)
        modes.add(link_file(source, train_dir / record.name))

    output.mkdir(parents=True, exist_ok=True)
    poses_path = output / "holdout_poses.csv"
    with poses_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for record in holdout:
            camera = cameras[record.camera_id]
            fx, fy, cx, cy = intrinsics(camera)
            writer.writerow(
                {
                    "image_name": record.name,
                    "qw": record.qvec[0],
                    "qx": record.qvec[1],
                    "qy": record.qvec[2],
                    "qz": record.qvec[3],
                    "tx": record.tvec[0],
                    "ty": record.tvec[1],
                    "tz": record.tvec[2],
                    "fx": fx,
                    "fy": fy,
                    "cx": cx,
                    "cy": cy,
                    "width": camera.width,
                    "height": camera.height,
                }
            )
    (output / "holdout_names.txt").write_text("\n".join(sorted(holdout_names)) + "\n", encoding="utf-8")
    report = {
        "scene": scene.name,
        "holdout_every": holdout_every,
        "train_images": len(train),
        "holdout_images": len(holdout),
        "link_modes": sorted(modes),
    }
    (output / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--holdout-every", type=int, default=8)
    parser.add_argument("--scenes", nargs="*")
    args = parser.parse_args()
    if args.holdout_every < 2:
        raise SystemExit("--holdout-every must be >= 2")
    names = args.scenes or sorted(path.name for path in args.prepared_root.iterdir() if path.is_dir())
    for name in names:
        report = build_scene(args.prepared_root / name, args.output_root / name, args.holdout_every)
        print(f"{name}: train={report['train_images']} holdout={report['holdout_images']}")


if __name__ == "__main__":
    main()
