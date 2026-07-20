"""Render all final scenes, validate the payload, and create submission ZIP."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def ranked_models(models: Path) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for ranking_path in sorted((models / "validation").glob("*/ranking.json")):
        payload = json.loads(ranking_path.read_text(encoding="utf-8"))
        scene = ranking_path.parent.name
        winner = Path(payload["best_model"]).name
        result[scene] = models / "full" / scene / f"final_{winner}"
    if len(result) != 7:
        raise RuntimeError(f"Expected 7 ranked scenes, found {len(result)}")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("/workspace/Bai1"))
    parser.add_argument("--gaussian-repo", type=Path, default=Path("/workspace/gaussian-splatting"))
    parser.add_argument("--variant", default="v2")
    args = parser.parse_args()
    suffix = f"_{args.variant}" if args.variant else ""
    project = args.project
    dataset = project / "dataset"
    models = project / "work" / f"models{suffix}"
    submission = project / "work" / f"submission{suffix}"
    scripts = project / "scripts"
    zip_path = project / f"Bai1_submission{suffix}.zip"
    done_marker = project / "work" / f"POST_TRAIN_DONE{suffix}"

    final_models = ranked_models(models)
    missing = [
        scene
        for scene, model_dir in final_models.items()
        if not (model_dir / "point_cloud" / "iteration_60000" / "point_cloud.ply").exists()
    ]
    if missing:
        raise RuntimeError(f"Full train is incomplete: {missing}")

    rife_weights = Path("/workspace/ECCV2022-RIFE/train_log/flownet.pkl")
    if not rife_weights.exists():
        print("[post] RIFE weights missing; using pure 3DGS", flush=True)

    for scene, model_dir in final_models.items():
        print(f"[post] rendering {scene}", flush=True)
        subprocess.run(
            [
                sys.executable,
                str(scripts / "render_targets.py"),
                "--gaussian-repo",
                str(args.gaussian_repo),
                "--model-dir",
                str(model_dir),
                "--poses",
                str(dataset / scene / "test" / "test_poses.csv"),
                "--output-dir",
                str(submission / scene),
                "--supersample",
                "1",
            ],
            check=True,
        )

    subprocess.run(
        [
            sys.executable,
            str(scripts / "validate_submission.py"),
            "--dataset-root",
            str(dataset),
            "--submission-root",
            str(submission),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(scripts / "package_submission.py"),
            "--dataset-root",
            str(dataset),
            "--submission-root",
            str(submission),
            "--output",
            str(zip_path),
            "--max-bytes",
            "345000000",
            "--quality-range",
            "95",
            "100",
        ],
        check=True,
    )
    if not zip_path.exists() or zip_path.stat().st_size == 0:
        raise RuntimeError("Submission ZIP was not created")

    done_marker.write_text(
        json.dumps({"zip": str(zip_path), "bytes": zip_path.stat().st_size}, indent=2),
        encoding="utf-8",
    )
    print(f"[post] completed: {zip_path} ({zip_path.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
