from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from colmap_io import qvec2rotmat
from render_targets import qvec2rotmat as renderer_qvec2rotmat


def test_identity_quaternion():
    assert np.allclose(qvec2rotmat(np.array([1.0, 0.0, 0.0, 0.0])), np.eye(3))


def test_quaternion_is_normalized():
    matrix = qvec2rotmat(np.array([2.0, 0.0, 0.0, 0.0]))
    assert np.allclose(matrix.T @ matrix, np.eye(3))
    assert np.isclose(np.linalg.det(matrix), 1.0)


def test_renderer_uses_same_colmap_rotation():
    qvec = np.array([0.9238795325, 0.0, 0.0, 0.3826834324])
    world_to_camera = qvec2rotmat(qvec)
    graphdeco_r = renderer_qvec2rotmat(qvec).T
    assert np.allclose(graphdeco_r.T, world_to_camera)


def test_colmap_translation_is_not_camera_center():
    qvec = np.array([1.0, 0.0, 0.0, 0.0])
    tvec = np.array([1.0, -2.0, 3.0])
    rotation = qvec2rotmat(qvec)
    camera_center = -rotation.T @ tvec
    assert np.allclose(camera_center, [-1.0, 2.0, -3.0])
