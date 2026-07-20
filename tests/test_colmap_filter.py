from pathlib import Path
import struct

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from colmap_io import Camera, ImageRecord, filter_images_binary, iter_images_binary, write_cameras_binary, read_cameras_binary


def write_fixture_images(path: Path):
    records = [
        ImageRecord(1, np.array([1.0, 0, 0, 0]), np.zeros(3), 1, "train.jpg", struct.pack("<Q", 0)),
        ImageRecord(2, np.array([1.0, 0, 0, 0]), np.zeros(3), 1, "hidden.jpg", struct.pack("<Q", 0)),
    ]
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(records)))
        for item in records:
            handle.write(struct.pack("<i7di", item.id, *item.qvec, *item.tvec, item.camera_id))
            handle.write(item.name.encode() + b"\0")
            handle.write(item.points_blob)


def test_filter_keeps_only_existing_names(tmp_path):
    source, destination = tmp_path / "images.bin", tmp_path / "filtered.bin"
    write_fixture_images(source)
    selected = filter_images_binary(source, destination, {"train.jpg"})
    assert [item.name for item in selected] == ["train.jpg"]
    assert [item.name for item in iter_images_binary(destination)] == ["train.jpg"]


def test_radial_camera_metadata_can_be_represented(tmp_path):
    path = tmp_path / "cameras.bin"
    write_cameras_binary({1: Camera(1, "SIMPLE_PINHOLE", 100, 80, np.array([50.0, 50.0, 40.0]))}, path)
    cameras = read_cameras_binary(path)
    assert cameras[1].model == "SIMPLE_PINHOLE"
    assert np.allclose(cameras[1].params, [50.0, 50.0, 40.0])
