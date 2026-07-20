#!/usr/bin/env python3
"""Inventory every scene and expose hidden/missing COLMAP camera records."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colmap_io import iter_images_binary, read_cameras_binary


def inspect_scene(scene: Path) -> dict:
    images_dir = scene / "train" / "images"
    sparse = scene / "train" / "sparse" / "0"
    poses_path = scene / "test" / "test_poses.csv"
    train_names = {path.name for path in images_dir.iterdir() if path.is_file()}
    registered = list(iter_images_binary(sparse / "images.bin"))
    registered_by_name = {image.name: image for image in registered}
    registered_names = {image.name for image in registered}
    with poses_path.open("r", encoding="utf-8-sig", newline="") as handle:
        test_rows = list(csv.DictReader(handle))
    test_names = {row["image_name"] for row in test_rows}
    cameras = read_cameras_binary(sparse / "cameras.bin")
    first_image = next(iter(images_dir.iterdir()))
    with Image.open(first_image) as image:
        rgb_size = image.size
    invalid_dimensions = [
        row["image_name"]
        for row in test_rows
        if (int(float(row["width"])), int(float(row["height"]))) != rgb_size
    ]
    quaternion_errors = []
    translation_errors = []
    intrinsic_errors = []
    for row in test_rows:
        image = registered_by_name.get(row["image_name"])
        if image is None:
            continue
        csv_qvec = np.asarray([float(row[key]) for key in ("qw", "qx", "qy", "qz")])
        csv_tvec = np.asarray([float(row[key]) for key in ("tx", "ty", "tz")])
        quaternion_errors.append(float(min(np.max(np.abs(csv_qvec - image.qvec)), np.max(np.abs(csv_qvec + image.qvec)))))
        translation_errors.append(float(np.max(np.abs(csv_tvec - image.tvec))))
        camera = cameras[image.camera_id]
        expected = np.asarray([float(row["fx"]), float(row["cx"]), float(row["cy"])])
        intrinsic_errors.append(float(np.max(np.abs(expected - camera.params[:3]))))
    report = {
        "scene": scene.name,
        "train_images": len(train_names),
        "test_poses": len(test_rows),
        "registered_images": len(registered_names),
        "registered_train": len(registered_names & train_names),
        "registered_test": len(registered_names & test_names),
        "extra_registered": len(registered_names - train_names - test_names),
        "train_test_name_overlap": len(train_names & test_names),
        "unregistered_train": sorted(train_names - registered_names),
        "unregistered_test": sorted(test_names - registered_names),
        "invalid_test_dimensions": invalid_dimensions,
        "rgb_size": list(rgb_size),
        "camera_models": sorted({camera.model for camera in cameras.values()}),
        "camera_params": {str(camera.id): camera.params.tolist() for camera in cameras.values()},
        "max_test_quaternion_error": max(quaternion_errors, default=None),
        "max_test_translation_error": max(translation_errors, default=None),
        "max_test_intrinsic_error": max(intrinsic_errors, default=None),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    reports = []
    for scene in sorted(path for path in args.dataset_root.iterdir() if path.is_dir()):
        if not (scene / "test" / "test_poses.csv").is_file():
            continue
        report = inspect_scene(scene)
        reports.append(report)
        print(
            f"{scene.name:9s} train={report['train_images']:3d} test={report['test_poses']:2d} "
            f"registered={report['registered_images']:3d} extra={report['extra_registered']:3d} "
            f"camera={','.join(report['camera_models'])} size={tuple(report['rgb_size'])}"
        )
    output = args.output or (args.dataset_root / "dataset_report.json")
    output.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print("Saved:", output)


if __name__ == "__main__":
    main()
