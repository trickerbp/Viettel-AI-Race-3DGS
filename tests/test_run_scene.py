from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from run_scene import SparseConsoleFilter, existing_background, latest_checkpoint, final_ply_exists


def test_latest_checkpoint_respects_iteration_limit(tmp_path):
    for iteration in (5000, 10000, 20000):
        (tmp_path / f"chkpnt{iteration}.pth").write_bytes(b"checkpoint")
    path, iteration = latest_checkpoint(tmp_path, 15000)
    assert path is not None and path.name == "chkpnt10000.pth"
    assert iteration == 10000


def test_final_ply_detection(tmp_path):
    target = tmp_path / "point_cloud" / "iteration_30000" / "point_cloud.ply"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"ply")
    assert final_ply_exists(tmp_path, 30000)
    assert not final_ply_exists(tmp_path, 60000)


def test_existing_background_reads_cfg_args(tmp_path):
    (tmp_path / "cfg_args").write_text(
        "Namespace(white_background=True, resolution=1)", encoding="utf-8"
    )
    assert existing_background(tmp_path) is True


def test_existing_background_reads_manifest_when_cfg_missing(tmp_path):
    (tmp_path / "run_manifest.json").write_text(
        '{"command": ["train.py", "--white_background"]}', encoding="utf-8"
    )
    assert existing_background(tmp_path) is True


def test_sparse_console_filter_training_and_camera_progress():
    output_filter = SparseConsoleFilter(iteration_every=1000, camera_every=10)

    assert not output_filter.should_print("Training progress:  3%| | 990/30000")
    assert output_filter.should_print("Training progress:  3%| | 1000/30000")
    assert not output_filter.should_print("Training progress:  3%| | 1000/30000, Loss=0.1")
    assert output_filter.should_print("Training progress: 100%| | 30000/30000")

    assert output_filter.should_print("Reading camera 1/240")
    assert not output_filter.should_print("Reading camera 2/240")
    assert output_filter.should_print("Reading camera 10/240")
    assert output_filter.should_print("Reading camera 240/240")


def test_sparse_console_filter_percent_progress():
    output_filter = SparseConsoleFilter(percent_every=10)

    assert not output_filter.should_print("Rendering progress:   3%| | 1/30")
    assert output_filter.should_print("Rendering progress:  10%| | 3/30")
    assert not output_filter.should_print("Rendering progress:  10%| | 3/30")
    assert output_filter.should_print("Rendering progress: 100%| | 30/30")


def test_sparse_console_filter_camera_zero_means_final_only():
    output_filter = SparseConsoleFilter(camera_every=0)

    assert not output_filter.should_print("Reading camera 1/240")
    assert not output_filter.should_print("Reading camera 230/240")
    assert output_filter.should_print("Reading camera 240/240")
