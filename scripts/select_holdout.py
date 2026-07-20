"""Record a deterministic LLFF-style holdout used for local model selection."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from colmap_io import iter_images_binary, read_cameras_binary  # noqa: E402


def select_scene(scene: Path, stride: int, write_pose_csv: bool) -> dict:
    records = sorted(iter_images_binary(scene / "sparse" / "0" / "images.bin"), key=lambda item: item.name)
    cameras = read_cameras_binary(scene / "sparse" / "0" / "cameras.bin")
    names = [record.name for record in records]
    test_names = [name for index, name in enumerate(names) if index % stride == 0]
    train_names = [name for index, name in enumerate(names) if index % stride != 0]
    missing = [name for name in names if not (scene / "images" / name).is_file()]
    if write_pose_csv:
        pose_path = scene / "holdout_poses.csv"
        with pose_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_name", "qw", "qx", "qy", "qz", "tx", "ty", "tz", "fx", "fy", "cx", "cy", "width", "height"])
            writer.writeheader()
            for record in records:
                if record.name not in test_names:
                    continue
                camera = cameras[record.camera_id]
                if camera.model == "PINHOLE":
                    fx, fy, cx, cy = camera.params
                else:
                    fx = fy = camera.params[0]
                    cx, cy = camera.params[1:3]
                writer.writerow({
                    "image_name": record.name,
                    "qw": record.qvec[0], "qx": record.qvec[1], "qy": record.qvec[2], "qz": record.qvec[3],
                    "tx": record.tvec[0], "ty": record.tvec[1], "tz": record.tvec[2],
                    "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                    "width": camera.width, "height": camera.height,
                })
    return {
        "scene": scene.name,
        "stride": stride,
        "registered_images": len(names),
        "train_names": train_names,
        "holdout_names": test_names,
        "missing_rgb": missing,
        "holdout_pose_csv": str(scene / "holdout_poses.csv") if write_pose_csv else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-root", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--write-pose-csv", action="store_true")
    args = parser.parse_args()
    if args.stride < 2:
        raise SystemExit("--stride must be >= 2")
    reports = [
        select_scene(scene, args.stride, args.write_pose_csv)
        for scene in sorted(args.prepared_root.iterdir())
        if scene.is_dir() and (scene / "sparse" / "0" / "images.bin").exists()
    ]
    output = args.output or (args.prepared_root / "holdout_manifest.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    for report in reports:
        print(f"{report['scene']}: train={len(report['train_names'])} holdout={len(report['holdout_names'])}")
    print(f"Saved: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
