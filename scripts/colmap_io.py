#!/usr/bin/env python3
"""Minimal COLMAP binary reader/writer needed by the competition pipeline."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator

import numpy as np


CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}
CAMERA_MODEL_IDS = {name: model_id for model_id, (name, _) in CAMERA_MODELS.items()}


@dataclass(frozen=True)
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray


@dataclass(frozen=True)
class ImageRecord:
    id: int
    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str
    points_blob: bytes


def read_exact(handle: BinaryIO, size: int) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise EOFError(f"Expected {size} bytes, received {len(data)}")
    return data


def read_c_string(handle: BinaryIO) -> str:
    data = bytearray()
    while True:
        value = read_exact(handle, 1)
        if value == b"\x00":
            return data.decode("utf-8")
        data.extend(value)


def read_cameras_binary(path: Path) -> dict[int, Camera]:
    cameras = {}
    with path.open("rb") as handle:
        count = struct.unpack("<Q", read_exact(handle, 8))[0]
        for _ in range(count):
            camera_id, model_id, width, height = struct.unpack("<iiQQ", read_exact(handle, 24))
            if model_id not in CAMERA_MODELS:
                raise ValueError(f"Unsupported COLMAP camera model id {model_id}")
            model, param_count = CAMERA_MODELS[model_id]
            params = np.asarray(struct.unpack(f"<{param_count}d", read_exact(handle, 8 * param_count)))
            cameras[camera_id] = Camera(camera_id, model, width, height, params)
    return cameras


def write_cameras_binary(cameras: dict[int, Camera], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(cameras)))
        for camera_id in sorted(cameras):
            camera = cameras[camera_id]
            model_id = CAMERA_MODEL_IDS[camera.model]
            expected = CAMERA_MODELS[model_id][1]
            if len(camera.params) != expected:
                raise ValueError(f"{camera.model} expects {expected} parameters, got {len(camera.params)}")
            handle.write(struct.pack("<iiQQ", camera.id, model_id, camera.width, camera.height))
            handle.write(struct.pack(f"<{expected}d", *map(float, camera.params)))


def iter_images_binary(path: Path) -> Iterator[ImageRecord]:
    with path.open("rb") as handle:
        count = struct.unpack("<Q", read_exact(handle, 8))[0]
        for _ in range(count):
            values = struct.unpack("<i7di", read_exact(handle, 64))
            image_id = values[0]
            qvec = np.asarray(values[1:5])
            tvec = np.asarray(values[5:8])
            camera_id = values[8]
            name = read_c_string(handle)
            point_count_bytes = read_exact(handle, 8)
            point_count = struct.unpack("<Q", point_count_bytes)[0]
            points_blob = point_count_bytes + read_exact(handle, point_count * 24)
            yield ImageRecord(image_id, qvec, tvec, camera_id, name, points_blob)


def write_image_record(handle: BinaryIO, image: ImageRecord) -> None:
    handle.write(
        struct.pack(
            "<i7di",
            image.id,
            *map(float, image.qvec),
            *map(float, image.tvec),
            image.camera_id,
        )
    )
    handle.write(image.name.encode("utf-8") + b"\x00")
    handle.write(image.points_blob)


def filter_images_binary(source: Path, destination: Path, keep_names: set[str]) -> list[ImageRecord]:
    selected = [image for image in iter_images_binary(source) if image.name in keep_names]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        handle.write(struct.pack("<Q", len(selected)))
        for image in selected:
            write_image_record(handle, image)
    return selected


def drop_radial_distortion(camera: Camera) -> Camera:
    if camera.model == "SIMPLE_RADIAL":
        focal, cx, cy, _k = camera.params
        return Camera(camera.id, "SIMPLE_PINHOLE", camera.width, camera.height, np.asarray([focal, cx, cy]))
    if camera.model in {"SIMPLE_PINHOLE", "PINHOLE"}:
        return camera
    raise ValueError(f"Graphdeco does not support camera model {camera.model}; explicit conversion is required")


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    qvec = np.asarray(qvec, dtype=np.float64)
    qvec /= np.linalg.norm(qvec)
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ]
    )
