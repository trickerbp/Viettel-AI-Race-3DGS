#!/usr/bin/env python3
"""Fail fast when a rendered submission has missing names or wrong dimensions."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image


def expected_name(image_name: str, force_png: bool) -> str:
    path = Path(image_name)
    return f"{path.stem}.png" if force_png else path.name


def validate_scene(dataset_scene: Path, output_scene: Path, force_png: bool = False) -> list[str]:
    errors = []
    poses_path = dataset_scene / "test" / "test_poses.csv"
    if not poses_path.is_file():
        return [f"Missing pose CSV: {poses_path}"]
    with poses_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {}
    for row in rows:
        name = expected_name(row["image_name"], force_png)
        expected[name] = (int(float(row["width"])), int(float(row["height"])))
    if not output_scene.is_dir():
        return [f"Missing output scene directory: {output_scene}"]

    actual = {path.name for path in output_scene.iterdir() if path.is_file() and not path.name.startswith("_")}
    for name in sorted(set(expected) - actual):
        errors.append(f"{output_scene.name}: missing {name}")
    for name in sorted(actual - set(expected)):
        errors.append(f"{output_scene.name}: unexpected {name}")
    for name in sorted(set(expected) & actual):
        path = output_scene / name
        try:
            with Image.open(path) as image:
                image.load()
                if image.size != expected[name]:
                    errors.append(f"{output_scene.name}/{name}: size {image.size}, expected {expected[name]}")
                if image.mode not in {"RGB", "RGBA"}:
                    errors.append(f"{output_scene.name}/{name}: mode {image.mode}, expected RGB/RGBA")
        except Exception as exc:
            errors.append(f"{output_scene.name}/{name}: unreadable image ({exc})")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--submission-root", type=Path, required=True)
    parser.add_argument("--force-png", action="store_true")
    args = parser.parse_args()

    scenes = sorted(path.name for path in args.dataset_root.iterdir() if (path / "test" / "test_poses.csv").is_file())
    errors = []
    for scene in scenes:
        scene_errors = validate_scene(args.dataset_root / scene, args.submission_root / scene, args.force_png)
        errors.extend(scene_errors)
        if not scene_errors:
            print(f"OK {scene}")
    if errors:
        print("\n".join(f"ERROR {error}" for error in errors))
        raise SystemExit(f"Submission validation failed with {len(errors)} error(s)")
    print(f"Submission valid: {len(scenes)} scenes")


if __name__ == "__main__":
    main()
