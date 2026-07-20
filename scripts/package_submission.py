#!/usr/bin/env python3
"""Validate and create a clean submission ZIP."""

from __future__ import annotations

import argparse
import io
import sys
import zipfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_submission import validate_scene


def image_entries(submission_root: Path, scenes: list[str]) -> list[tuple[Path, str]]:
    return [
        (image, f"{scene}/{image.name}")
        for scene in scenes
        for image in sorted((submission_root / scene).iterdir())
        if image.is_file() and not image.name.startswith("_")
    ]


def create_archive(output: Path, entries: list[tuple[Path, str]], jpeg_quality: int | None) -> None:
    compression = zipfile.ZIP_STORED if jpeg_quality is not None else zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(output, "w", compression=compression, compresslevel=None if jpeg_quality else 6) as archive:
        for image_path, archive_name in entries:
            if jpeg_quality is None:
                archive.write(image_path, arcname=archive_name)
                continue
            with Image.open(image_path) as image:
                buffer = io.BytesIO()
                image.convert("RGB").save(
                    buffer,
                    format="JPEG",
                    quality=jpeg_quality,
                    subsampling=0,
                    optimize=True,
                )
            # Keep the exact organizer filename even when its suffix is .JPG.
            archive.writestr(archive_name, buffer.getvalue())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--submission-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--force-png", action="store_true")
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=None,
        help="Hard ZIP budget. If set, choose the highest JPEG quality in --quality-range that fits.",
    )
    parser.add_argument("--quality-range", type=int, nargs=2, metavar=("MIN", "MAX"), default=(95, 100))
    args = parser.parse_args()

    scenes = sorted(path.name for path in args.dataset_root.iterdir() if (path / "test" / "test_poses.csv").is_file())
    errors = []
    for scene in scenes:
        errors.extend(validate_scene(args.dataset_root / scene, args.submission_root / scene, args.force_png))
    if errors:
        raise SystemExit("Cannot package invalid submission:\n" + "\n".join(errors))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    entries = image_entries(args.submission_root, scenes)
    if args.max_bytes is None:
        create_archive(args.output, entries, jpeg_quality=None)
        quality_text = "lossless payload"
    else:
        minimum, maximum = args.quality_range
        if args.max_bytes <= 0 or not 1 <= minimum <= maximum <= 100:
            raise SystemExit("Invalid --max-bytes/--quality-range")
        selected = None
        for quality in range(maximum, minimum - 1, -1):
            create_archive(args.output, entries, jpeg_quality=quality)
            size = args.output.stat().st_size
            print(f"JPEG quality {quality}: {size / 1024 / 1024:.1f} MiB")
            if size <= args.max_bytes:
                selected = quality
                break
        if selected is None:
            args.output.unlink(missing_ok=True)
            raise SystemExit(
                f"No quality in [{minimum}, {maximum}] fits {args.max_bytes} bytes; lower --quality-range MIN"
            )
        quality_text = f"JPEG q{selected}, 4:4:4"
    print(
        f"Created {args.output} ({args.output.stat().st_size / 1024 / 1024:.1f} MiB, {quality_text})"
    )


if __name__ == "__main__":
    main()
