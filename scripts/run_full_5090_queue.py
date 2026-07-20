"""Run all ranked full profiles sequentially with RTX 5090 OOM recovery."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


CHECKPOINT_RE = re.compile(r"chkpnt(\d+)\.pth$")


def process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def latest_checkpoint(model_dir: Path) -> tuple[Path | None, int]:
    candidates: list[tuple[int, Path]] = []
    for path in model_dir.glob("chkpnt*.pth"):
        match = CHECKPOINT_RE.match(path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    if not candidates:
        return None, 0
    iteration, path = max(candidates)
    return path, iteration


def ranked_profiles(validation_root: Path) -> list[tuple[str, str, float, int, float, str]]:
    profiles: list[tuple[str, str, float, int, float, str]] = []
    for ranking_path in sorted(validation_root.glob("*/ranking.json")):
        payload = json.loads(ranking_path.read_text(encoding="utf-8"))
        scene = ranking_path.parent.name
        winner = Path(payload["best_model"]).name
        profile = f"final_{winner}"
        sparse = winner.startswith("sparse_")
        perceptual = "perceptual_" in winner
        profiles.append(
            (
                scene,
                profile,
                0.00018 if sparse else 0.0002,
                18_000 if sparse else 15_000,
                0.35 if perceptual else 0.2,
                "sparse_adam" if sparse else "default",
            )
        )
    if len(profiles) != 7:
        raise RuntimeError(f"Expected 7 scene rankings, found {len(profiles)}")
    return profiles


def run_profile(
    *,
    project: Path,
    gaussian_repo: Path,
    scene: str,
    profile: str,
    prepared_root: Path,
    models_root: Path,
    threshold: float = 0.0002,
    densify_until: int = 15_000,
    lambda_dssim: float = 0.2,
    optimizer: str = "default",
    force: bool = False,
) -> int:
    command = [
        sys.executable,
        str(project / "scripts" / "run_scene.py"),
        "--repo",
        str(gaussian_repo),
        "--source",
        str(prepared_root / scene),
        "--model",
        str(models_root / "full" / scene / profile),
        "--iterations",
        "60000",
        "--resolution",
        "1",
        "--checkpoint-every",
        "5000",
        "--densify-until-iter",
        str(densify_until),
        "--densify-grad-threshold",
        str(threshold),
        "--lambda-dssim",
        str(lambda_dssim),
        "--optimizer-type",
        optimizer,
        "--antialiasing",
        "--console-iteration-every",
        "1000",
        "--console-camera-every",
        "0",
        "--console-percent-every",
        "10",
    ]
    if profile.endswith("white"):
        command.append("--white-background")
    if force:
        command.append("--force")
    print("[queue]", " ".join(command), flush=True)
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    return subprocess.run(command, env=env).returncode


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path("/workspace/Bai1"))
    parser.add_argument("--gaussian-repo", type=Path, default=Path("/workspace/gaussian-splatting"))
    parser.add_argument("--wait-pid", type=int, default=0)
    parser.add_argument("--variant", default="v2", help="Work suffix: v2 uses prepared_v2/models_v2")
    args = parser.parse_args()

    if args.wait_pid:
        print(f"[queue] waiting for PID {args.wait_pid}", flush=True)
        while process_exists(args.wait_pid):
            time.sleep(30)

    suffix = f"_{args.variant}" if args.variant else ""
    prepared_root = args.project / "work" / f"prepared{suffix}"
    models_root = args.project / "work" / f"models{suffix}"
    validation_root = models_root / "validation"
    for scene, profile, threshold, densify_until, lambda_dssim, optimizer in ranked_profiles(validation_root):
        model_dir = models_root / "full" / scene / profile
        final_ply = model_dir / "point_cloud" / "iteration_60000" / "point_cloud.ply"
        if final_ply.exists():
            print(f"[queue] skip completed {scene}/{profile}", flush=True)
            continue

        return_code = run_profile(
            project=args.project,
            gaussian_repo=args.gaussian_repo,
            scene=scene,
            profile=profile,
            prepared_root=prepared_root,
            models_root=models_root,
            threshold=threshold,
            densify_until=densify_until,
            lambda_dssim=lambda_dssim,
            optimizer=optimizer,
        )
        if return_code != 0:
            log_text = (model_dir / "train.log").read_text(errors="ignore") if (model_dir / "train.log").exists() else ""
            checkpoint, iteration = latest_checkpoint(model_dir)
            if "CUDA out of memory" not in log_text:
                raise RuntimeError(f"Training failed for {scene}/{profile} with code {return_code}")

            if checkpoint is not None:
                # Preserve all Gaussians accumulated up to the last safe save,
                # then stop further splitting and spend the remaining steps refining.
                print(f"[queue] OOM recovery from {checkpoint.name}; disabling further densification", flush=True)
                return_code = run_profile(
                    project=args.project,
                    gaussian_repo=args.gaussian_repo,
                    scene=scene,
                    profile=profile,
                    prepared_root=prepared_root,
                    models_root=models_root,
                    densify_until=iteration,
                    threshold=threshold,
                    lambda_dssim=lambda_dssim,
                    optimizer=optimizer,
                )
            else:
                print("[queue] OOM before first checkpoint; restarting with threshold 0.0003", flush=True)
                return_code = run_profile(
                    project=args.project,
                    gaussian_repo=args.gaussian_repo,
                    scene=scene,
                    profile=profile,
                    prepared_root=prepared_root,
                    models_root=models_root,
                    threshold=0.0003,
                    densify_until=12_000,
                    lambda_dssim=lambda_dssim,
                    optimizer=optimizer,
                    force=True,
                )

        if return_code != 0 or not final_ply.exists():
            raise RuntimeError(f"Full profile did not complete: {scene}/{profile}")
        print(f"[queue] completed {scene}/{profile}", flush=True)

    marker = models_root / "full" / "ALL_FULL_PROFILES_DONE"
    marker.write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), encoding="ascii")
    print("[queue] all 7 profiles completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
