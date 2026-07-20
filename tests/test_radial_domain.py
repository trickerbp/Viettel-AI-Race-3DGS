import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from colmap_io import Camera, ImageRecord
from prepare_scenes import undistort_radial_images
from render_targets import RadialRedistorter


def write_metadata(path: Path, *, k1: float) -> None:
    path.write_text(
        json.dumps(
            {
                "model": "SIMPLE_RADIAL",
                "width": 8,
                "height": 6,
                "fx": 20.0,
                "fy": 20.0,
                "cx": 3.5,
                "cy": 2.5,
                "k1": k1,
            }
        ),
        encoding="utf-8",
    )


def test_zero_radial_distortion_is_identity(tmp_path):
    metadata = tmp_path / "distortion.json"
    write_metadata(metadata, k1=0.0)
    image = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
    result = RadialRedistorter(metadata).apply(image)
    assert np.array_equal(result, image)


def test_radial_map_keeps_shape_and_dtype(tmp_path):
    metadata = tmp_path / "distortion.json"
    write_metadata(metadata, k1=0.01)
    image = np.full((6, 8, 3), 127, dtype=np.uint8)
    result = RadialRedistorter(metadata).apply(image)
    assert result.shape == image.shape
    assert result.dtype == image.dtype


def test_prepare_radial_images_writes_lossless_payload_and_metadata(tmp_path):
    source = tmp_path / "source"
    destination = tmp_path / "prepared"
    source.mkdir()
    Image.fromarray(np.full((6, 8, 3), 140, dtype=np.uint8)).save(source / "frame.jpg")
    camera = Camera(1, "SIMPLE_RADIAL", 8, 6, np.asarray([20.0, 3.5, 2.5, 0.01]))
    record = ImageRecord(1, np.asarray([1.0, 0.0, 0.0, 0.0]), np.zeros(3), 1, "frame.jpg", b"")

    metadata = undistort_radial_images(source, destination, {1: camera}, [record])

    with Image.open(destination / "frame.jpg") as image:
        assert image.format == "PNG"
        assert image.size == (8, 6)
    assert metadata["training_domain"] == "undistorted"
    assert metadata["submission_domain"] == "original_radial"
    assert metadata["k1"] == 0.01
