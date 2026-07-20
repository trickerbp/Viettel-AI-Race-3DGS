import csv
import zipfile
from pathlib import Path

from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from validate_submission import validate_scene
from evaluate_holdout import official_score
from package_submission import create_archive


def test_submission_validator_accepts_exact_dimensions(tmp_path):
    dataset_scene = tmp_path / "dataset" / "bonsai"
    output_scene = tmp_path / "submission" / "bonsai"
    (dataset_scene / "test").mkdir(parents=True)
    output_scene.mkdir(parents=True)
    with (dataset_scene / "test" / "test_poses.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_name", "width", "height"])
        writer.writeheader()
        writer.writerow({"image_name": "frame_0001.JPG", "width": 4, "height": 3})
    Image.new("RGB", (4, 3), (10, 20, 30)).save(output_scene / "frame_0001.JPG", format="PNG")
    assert validate_scene(dataset_scene, output_scene) == []


def test_official_score_matches_round_one_formula():
    score = official_score(23.742618, 0.786317, 0.182863)
    assert abs(score - 0.705206) < 1e-5


def test_budget_archive_transcodes_to_jpeg_without_renaming(tmp_path):
    source = tmp_path / "frame_0001.JPG"
    Image.new("RGB", (16, 12), (10, 20, 30)).save(source, format="PNG")
    output = tmp_path / "submission.zip"

    create_archive(output, [(source, "scene/frame_0001.JPG")], jpeg_quality=98)

    with zipfile.ZipFile(output) as archive:
        assert archive.namelist() == ["scene/frame_0001.JPG"]
        with archive.open("scene/frame_0001.JPG") as handle:
            assert Image.open(handle).format == "JPEG"
