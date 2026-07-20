#!/usr/bin/env python3
"""Create Graphdeco-compatible scenes without hidden/missing camera records."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colmap_io import (
    drop_radial_distortion,
    filter_images_binary,
    read_cameras_binary,
    write_cameras_binary,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def available_images(images_dir: Path) -> dict[str, Path]:
    return {path.name: path for path in images_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES}


def link_images(source: Path, destination: Path, copy_images: bool) -> str:
    if destination.exists() or destination.is_symlink():
        return "existing"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not copy_images:
        try:
            destination.symlink_to(source.resolve(), target_is_directory=True)
            return "directory-symlink"
        except OSError:
            pass
    destination.mkdir(parents=True, exist_ok=True)
    mode = "copy"
    for image in source.iterdir():
        if not image.is_file():
            continue
        target = destination / image.name
        if target.exists():
            continue
        if not copy_images:
            try:
                os.link(image, target)
                mode = "hardlink"
                continue
            except OSError:
                pass
        shutil.copy2(image, target)
    return mode


def reset_generated_directory(path: Path) -> None:
    if path.is_symlink():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def undistort_radial_images(source: Path, destination: Path, cameras, image_records) -> dict:
    radial_cameras = [camera for camera in cameras.values() if camera.model == "SIMPLE_RADIAL"]
    if not radial_cameras:
        raise ValueError("--undistort-radial requested but the scene has no SIMPLE_RADIAL camera")
    if len(radial_cameras) != 1:
        raise ValueError("Target rendering currently supports one SIMPLE_RADIAL camera per scene")

    reset_generated_directory(destination)
    for record in image_records:
        camera = cameras[record.camera_id]
        image = cv2.imread(str(source / record.name), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot read image for undistortion: {source / record.name}")
        if camera.model == "SIMPLE_RADIAL":
            focal, cx, cy, k1 = map(float, camera.params)
            matrix = np.asarray([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]])
            image = cv2.undistort(image, matrix, np.asarray([k1, 0.0, 0.0, 0.0]), None, matrix)
        # Preserve exact COLMAP names while avoiding another lossy JPEG encode.
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        Image.fromarray(rgb).save(destination / record.name, format="PNG")

    camera = radial_cameras[0]
    focal, cx, cy, k1 = map(float, camera.params)
    return {
        "enabled": True,
        "model": camera.model,
        "width": camera.width,
        "height": camera.height,
        "fx": focal,
        "fy": focal,
        "cx": cx,
        "cy": cy,
        "k1": k1,
        "training_domain": "undistorted",
        "submission_domain": "original_radial",
    }


def prepare_scene(scene_dir: Path, output_dir: Path, copy_images: bool, undistort_radial: bool = False) -> dict:
    train_dir = scene_dir / "train"
    source_sparse = train_dir / "sparse" / "0"
    source_images = train_dir / "images"
    poses = scene_dir / "test" / "test_poses.csv"
    required = [source_sparse / "cameras.bin", source_sparse / "images.bin", source_sparse / "points3D.bin", source_images, poses]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Incomplete scene {scene_dir.name}: {missing}")

    images = available_images(source_images)
    output_sparse = output_dir / "sparse" / "0"
    output_sparse.mkdir(parents=True, exist_ok=True)

    cameras = read_cameras_binary(source_sparse / "cameras.bin")
    converted = {camera_id: drop_radial_distortion(camera) for camera_id, camera in cameras.items()}
    write_cameras_binary(converted, output_sparse / "cameras.bin")
    selected = filter_images_binary(source_sparse / "images.bin", output_sparse / "images.bin", set(images))
    selected_names = {image.name for image in selected}
    if selected_names != set(images):
        missing_registration = sorted(set(images) - selected_names)
        raise ValueError(f"{scene_dir.name}: {len(missing_registration)} train image(s) absent from images.bin: {missing_registration[:5]}")

    radial_present = any(camera.model == "SIMPLE_RADIAL" for camera in cameras.values())
    distortion = None
    if undistort_radial and radial_present:
        distortion = undistort_radial_images(source_images, output_dir / "images", cameras, selected)
        link_mode = "undistorted-png-payload"
    else:
        link_mode = link_images(source_images, output_dir / "images", copy_images)
    distortion_path = output_dir / "distortion.json"
    if distortion is not None:
        distortion_path.write_text(json.dumps(distortion, indent=2), encoding="utf-8")
    elif distortion_path.exists():
        distortion_path.unlink()

    for filename in ("points3D.bin", "points3D.ply"):
        source = source_sparse / filename
        if source.exists():
            shutil.copy2(source, output_sparse / filename)
    test_dir = output_dir / "test"
    test_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(poses, test_dir / "test_poses.csv")

    manifest = {
        "scene": scene_dir.name,
        "source": str(scene_dir.resolve()),
        "train_images": len(images),
        "registered_train_images": len(selected),
        "camera_models_before": sorted({camera.model for camera in cameras.values()}),
        "camera_models_after": sorted({camera.model for camera in converted.values()}),
        "image_link_mode": link_mode,
        "radial_undistorted": bool(distortion),
        "radial_dropped_without_undistortion": bool(radial_present and not distortion),
    }
    (output_dir / "prepare_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scenes", nargs="*")
    parser.add_argument("--copy-images", action="store_true", help="Copy RGBs instead of symlink/hardlink")
    parser.add_argument("--undistort-radial", action="store_true", help="Undistort SIMPLE_RADIAL RGBs before pinhole training")
    args = parser.parse_args()

    scenes = args.scenes or sorted(path.name for path in args.dataset_root.iterdir() if path.is_dir())
    reports = []
    for scene in scenes:
        report = prepare_scene(
            args.dataset_root / scene,
            args.output_root / scene,
            args.copy_images,
            undistort_radial=args.undistort_radial,
        )
        reports.append(report)
        print(
            f"{scene}: {report['registered_train_images']} images, "
            f"{report['camera_models_before']} -> {report['camera_models_after']} ({report['image_link_mode']})"
        )
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "prepare_report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
