"""Run a pinned Graphdeco 3DGS training job with safe resume and Drive sync.

This wrapper intentionally keeps the upstream training code unchanged. It records
the exact command, periodically copies checkpoints to an rclone remote, and can
be rerun after a pre-emption/runtime disconnect without losing progress.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path


CHECKPOINT_RE = re.compile(r"^chkpnt(\d+)\.pth$")
CAMERA_PROGRESS_RE = re.compile(r"Reading camera\s+(\d+)/(\d+)")
TRAIN_PROGRESS_RE = re.compile(r"Training progress:.*\|\s*(\d+)/(\d+)")
PERCENT_PROGRESS_RE = re.compile(r"([^:\r\n]+ progress:)\s*(\d+)%")


class SparseConsoleFilter:
    """Keep console output readable while preserving the full train.log."""

    def __init__(self, *, iteration_every: int = 1_000, camera_every: int = 10, percent_every: int = 10):
        self.iteration_every = iteration_every
        self.camera_every = camera_every
        self.percent_every = percent_every
        self.last_training_iteration = -1
        self.last_camera = -1
        self.last_percent: dict[str, int] = {}

    def should_print(self, line: str) -> bool:
        camera_match = CAMERA_PROGRESS_RE.search(line)
        if camera_match:
            current, total = (int(value) for value in camera_match.groups())
            if self.camera_every <= 0:
                selected = current == total
            else:
                selected = current in {1, total} or current % self.camera_every == 0
            if selected and current != self.last_camera:
                self.last_camera = current
                return True
            return False

        training_match = TRAIN_PROGRESS_RE.search(line)
        if training_match:
            current, total = (int(value) for value in training_match.groups())
            selected = current in {1, total} or (
                self.iteration_every > 0 and current % self.iteration_every == 0
            )
            if selected and current != self.last_training_iteration:
                self.last_training_iteration = current
                return True
            return False

        percent_match = PERCENT_PROGRESS_RE.search(line)
        if percent_match:
            label, percent_text = percent_match.groups()
            percent = int(percent_text)
            selected = percent in {0, 100} or (self.percent_every > 0 and percent % self.percent_every == 0)
            if selected and self.last_percent.get(label) != percent:
                self.last_percent[label] = percent
                return True
            return False

        return True


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def latest_checkpoint(model_path: Path, max_iteration: int) -> tuple[Path | None, int]:
    candidates: list[tuple[int, Path]] = []
    for item in model_path.glob("chkpnt*.pth"):
        match = CHECKPOINT_RE.match(item.name)
        if match:
            iteration = int(match.group(1))
            if iteration <= max_iteration:
                candidates.append((iteration, item))
    if not candidates:
        return None, 0
    iteration, path = max(candidates, key=lambda pair: pair[0])
    return path, iteration


def final_ply_exists(model_path: Path, iteration: int) -> bool:
    return (model_path / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply").exists()


def existing_background(model_path: Path) -> bool | None:
    """Read the background used by an existing run before resuming it."""
    cfg_path = model_path / "cfg_args"
    if cfg_path.is_file():
        match = re.search(r"white_background\s*=\s*(True|False)", cfg_path.read_text(encoding="utf-8"))
        if match:
            return match.group(1) == "True"
    manifest_path = model_path / "run_manifest.json"
    if manifest_path.is_file():
        try:
            command = json.loads(manifest_path.read_text(encoding="utf-8")).get("command", [])
        except (OSError, json.JSONDecodeError):
            command = []
        if isinstance(command, list) and command:
            return "--white_background" in command
    return None


def _rclone_copy(
    local_path: Path,
    remote_path: str,
    *,
    include: tuple[str, ...] = (),
    exclude: tuple[str, ...] = (),
    mirror: bool = False,
    background: bool = False,
    wait_for_lock: bool = False,
) -> bool:
    if not remote_path:
        return True
    # Colab can use the mounted Drive path directly; Vast uses an rclone remote.
    if ":" not in remote_path:
        import shutil

        destination = Path(remote_path)
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local_path, destination, dirs_exist_ok=True)
        print(f"[sync] copied {local_path} -> {destination}", flush=True)
        return True
    if not shutil_which("rclone"):
        print("[sync] rclone not found; checkpoints remain local", flush=True)
        return False
    command = [
        "rclone",
        "sync" if mirror else "copy",
        str(local_path),
        remote_path,
        "--transfers",
        "2",
        "--checkers",
        "4",
        "--log-level",
        "ERROR",
    ]
    # Larger Drive chunks reduce request overhead for the large PLY/checkpoint
    # files. This flag is backend-specific, so only add it for the Drive remote.
    if remote_path.startswith("gdrive:"):
        command.extend(["--drive-chunk-size", "128M"])
    for pattern in include:
        command.extend(["--include", pattern])
    for pattern in exclude:
        command.extend(["--exclude", pattern])
    if background:
        lock_command = ["flock"]
        if not wait_for_lock:
            lock_command.append("-n")
        lock_command.extend(["/tmp/bai1-rclone-sync.lock", *command])
        sync_log = local_path / "sync.log"
        with sync_log.open("a", encoding="utf-8") as log_file:
            subprocess.Popen(
                lock_command,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print(f"[sync] queued {local_path} -> {remote_path}", flush=True)
        return True
    result = subprocess.run(command, text=True, capture_output=True)
    if result.returncode != 0:
        print(f"[sync] warning: rclone copy failed ({result.returncode}): {result.stderr.strip()}", flush=True)
        return False
    else:
        print(f"[sync] copied {local_path} -> {remote_path}", flush=True)
        return True


def shutil_which(command: str) -> str | None:
    # Avoid importing shutil in the hot path while keeping this module easy to copy.
    import shutil

    return shutil.which(command)


def periodic_sync(
    process: subprocess.Popen[str],
    local_path: Path,
    remote_path: str,
    interval: int,
    stop_event: threading.Event,
    sync_lock: threading.Lock,
) -> None:
    if interval <= 0:
        return
    while process.poll() is None:
        if stop_event.wait(interval):
            return
        if process.poll() is None:
            checkpoint, _ = latest_checkpoint(local_path, 10**12)
            if checkpoint is None:
                continue
            # Final checkpoints are several GB. Retain only the two newest
            # locally so a 60k run cannot fill the instance disk.
            checkpoints: list[tuple[int, Path]] = []
            for item in local_path.glob("chkpnt*.pth"):
                match = CHECKPOINT_RE.match(item.name)
                if match:
                    checkpoints.append((int(match.group(1)), item))
            for _, old_checkpoint in sorted(checkpoints)[:-2]:
                old_checkpoint.unlink(missing_ok=True)
            if not remote_path:
                continue
            # Only the newest resumable checkpoint and static metadata are needed.
            include = (
                checkpoint.name,
                "cfg_args",
                "cameras.json",
                "input.ply",
                "run_manifest.json",
            )
            with sync_lock:
                _rclone_copy(
                    local_path,
                    remote_path,
                    include=include,
                    background=":" in remote_path,
                )


def prune_checkpoints(model_path: Path, *, keep_iteration: int | None = None) -> int:
    removed = 0
    for checkpoint in model_path.glob("chkpnt*.pth"):
        match = CHECKPOINT_RE.match(checkpoint.name)
        if match and (keep_iteration is None or int(match.group(1)) != keep_iteration):
            checkpoint.unlink()
            removed += 1
    if removed:
        print(f"[cleanup] removed {removed} local checkpoint(s) from {model_path}", flush=True)
    return removed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Graphdeco gaussian-splatting checkout")
    parser.add_argument("--source", required=True, type=Path, help="Prepared scene with train/images and sparse/0")
    parser.add_argument("--model", required=True, type=Path, help="Output directory for one profile")
    parser.add_argument("--iterations", type=int, default=30_000)
    parser.add_argument("--checkpoint-every", type=int, default=5_000)
    parser.add_argument("--test-iterations", type=int, nargs="*", default=None)
    parser.add_argument("--save-iterations", type=int, nargs="*", default=None)
    parser.add_argument("--resolution", type=int, default=1, help="1 keeps native resolution; -1 auto-downscales widths over 1600")
    parser.add_argument("--densify-until-iter", type=int, default=15_000)
    parser.add_argument("--densify-from-iter", type=int, default=500)
    parser.add_argument("--densification-interval", type=int, default=100)
    parser.add_argument("--densify-grad-threshold", type=float, default=0.0002)
    parser.add_argument("--opacity-reset-interval", type=int, default=3_000)
    parser.add_argument("--position-lr-max-steps", type=int, default=None)
    parser.add_argument("--percent-dense", type=float, default=0.01)
    parser.add_argument("--lambda-dssim", type=float, default=0.2)
    parser.add_argument("--optimizer-type", choices=["default", "sparse_adam"], default="default")
    parser.add_argument("--eval", action="store_true", help="Use Graphdeco's LLFF-style holdout split")
    parser.add_argument("--antialiasing", action="store_true")
    parser.add_argument("--white-background", action="store_true")
    parser.add_argument("--force", action="store_true", help="Start a new run even if final point cloud exists")
    parser.add_argument(
        "--sync-target",
        default="",
        help="Optional rclone destination, e.g. remote:project/artifacts/scene",
    )
    parser.add_argument("--sync-interval", type=int, default=300, help="Seconds between checkpoint copies; 0 disables")
    parser.add_argument(
        "--sync-checkpoints",
        action="store_true",
        help="Upload resumable checkpoints; disabled by default to prioritize final artifacts",
    )
    parser.add_argument("--console-iteration-every", type=int, default=1_000)
    parser.add_argument("--console-camera-every", type=int, default=0)
    parser.add_argument("--console-percent-every", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="Extra upstream train.py flags")
    return parser


def _positive_iterations(total: int, every: int) -> list[int]:
    if every <= 0:
        return [total]
    values = list(range(every, total + 1, every))
    if total not in values:
        values.append(total)
    return sorted(set(values))


def main() -> int:
    args = build_parser().parse_args()
    repo = args.repo.expanduser().resolve()
    source = args.source.expanduser().resolve()
    model = args.model.expanduser().resolve()
    train_py = repo / "train.py"
    if not train_py.exists():
        raise SystemExit(f"Graphdeco train.py not found: {train_py}")
    if not (source / "images").exists() or not (source / "sparse" / "0").exists():
        raise SystemExit(f"Prepared scene is incomplete: {source}")
    if args.iterations <= 0:
        raise SystemExit("--iterations must be positive")

    model.mkdir(parents=True, exist_ok=True)
    previous_background = existing_background(model)
    if previous_background is not None and previous_background != args.white_background and not args.force:
        requested = "white" if args.white_background else "black"
        existing = "white" if previous_background else "black"
        raise SystemExit(
            f"Background mismatch for {model}: existing run is {existing}, requested {requested}. "
            "Use a new model directory or --force; do not resume across profiles."
        )
    checkpoint, checkpoint_iteration = latest_checkpoint(model, args.iterations)
    if not args.force and final_ply_exists(model, args.iterations):
        print(f"[skip] final point cloud already exists: {model}")
        # A completed model is already synced by the completion path. Avoid
        # re-uploading migrated models on every validation rerun (and avoid
        # unnecessary Drive API calls); use --force to intentionally retrain.
        return 0
    if checkpoint_iteration == args.iterations:
        # Resuming at the terminal iteration makes Graphdeco execute zero loop steps,
        # so it cannot recreate a missing final PLY. Fall back one checkpoint.
        checkpoint, checkpoint_iteration = latest_checkpoint(model, args.iterations - 1)
        if checkpoint is None:
            raise SystemExit(
                f"Found terminal checkpoint but no final PLY in {model}; "
                "rerun with a fresh --model directory or restore an earlier checkpoint."
            )
        print(f"[resume] terminal save incomplete; falling back to {checkpoint.name}")

    test_iterations = args.test_iterations if args.test_iterations is not None else [
        value for value in (7_000, 15_000, args.iterations) if value <= args.iterations
    ]
    if not test_iterations:
        test_iterations = [args.iterations]
    save_iterations = args.save_iterations if args.save_iterations is not None else [args.iterations]
    checkpoint_iterations = _positive_iterations(args.iterations, args.checkpoint_every)

    command = [
        sys.executable,
        "train.py",
        "-s",
        str(source),
        "-m",
        str(model),
        "--iterations",
        str(args.iterations),
        "--resolution",
        str(args.resolution),
        "--densify_until_iter",
        str(args.densify_until_iter),
        "--densify_from_iter",
        str(args.densify_from_iter),
        "--densification_interval",
        str(args.densification_interval),
        "--densify_grad_threshold",
        str(args.densify_grad_threshold),
        "--opacity_reset_interval",
        str(args.opacity_reset_interval),
        "--position_lr_max_steps",
        str(args.position_lr_max_steps or args.iterations),
        "--percent_dense",
        str(args.percent_dense),
        "--lambda_dssim",
        str(args.lambda_dssim),
        "--optimizer_type",
        args.optimizer_type,
        "--test_iterations",
        *[str(item) for item in test_iterations],
        "--save_iterations",
        *[str(item) for item in save_iterations],
        "--checkpoint_iterations",
        *[str(item) for item in checkpoint_iterations],
    ]
    if args.eval:
        command.append("--eval")
    if args.antialiasing:
        command.append("--antialiasing")
    if args.white_background:
        command.append("--white_background")
    if checkpoint is not None and not args.force:
        command.extend(["--start_checkpoint", str(checkpoint)])
        print(f"[resume] {checkpoint.name} (iteration {checkpoint_iteration})")

    command.extend(args.extra)
    print("[run]", " ".join(repr(part) if " " in part else part for part in command), flush=True)
    if args.dry_run:
        return 0

    manifest = {
        "started_at": utc_now(),
        "repo": str(repo),
        "source": str(source),
        "model": str(model),
        "command": command,
        "resume_checkpoint": str(checkpoint) if checkpoint else None,
        "status": "running",
    }
    (model / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    env = os.environ.copy()
    # Graphdeco checkpoints contain optimizer state and NumPy scalars. PyTorch
    # 2.6 defaults torch.load() to weights_only=True, so trusted checkpoints
    # created by this pipeline need the legacy full loader when resuming.
    env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    log_path = model / "train.log"
    console_filter = SparseConsoleFilter(
        iteration_every=args.console_iteration_every,
        camera_every=args.console_camera_every,
        percent_every=args.console_percent_every,
    )
    with log_path.open("a", encoding="utf-8", buffering=1) as log_file:
        process = subprocess.Popen(
            command,
            cwd=repo,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        sync_stop = threading.Event()
        sync_lock = threading.Lock()
        sync_thread = threading.Thread(
            target=periodic_sync,
            args=(process, model, args.sync_target if args.sync_checkpoints else "", args.sync_interval, sync_stop, sync_lock),
            daemon=True,
        )
        sync_thread.start()
        try:
            assert process.stdout is not None
            for line in process.stdout:
                log_file.write(line)
                if console_filter.should_print(line):
                    print(line, end="", flush=True)
            return_code = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            process.wait(timeout=60)
            return_code = 130
        finally:
            sync_stop.set()
            sync_thread.join()

    manifest["finished_at"] = utc_now()
    manifest["return_code"] = return_code
    manifest["status"] = "completed" if return_code == 0 else "failed"
    (model / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if return_code != 0:
        print(f"[error] train.py exited with code {return_code}; rerun the same command to resume", flush=True)
        return return_code
    # A completed PLY is sufficient for rendering. Keep only the terminal
    # checkpoint during the final sync only when explicitly requested.
    if args.sync_target and final_ply_exists(model, args.iterations):
        prune_checkpoints(model, keep_iteration=args.iterations)
    final_ready = bool(args.sync_target and final_ply_exists(model, args.iterations))
    background_final_sync = bool(final_ready and ":" in args.sync_target)
    final_excludes = ["train.log", "sync.log"]
    if not args.sync_checkpoints:
        final_excludes.append("chkpnt*.pth")
    with sync_lock:
        sync_ok = _rclone_copy(
            model,
            args.sync_target,
            exclude=tuple(final_excludes),
            mirror=final_ready,
            background=background_final_sync,
            wait_for_lock=background_final_sync,
        )
    if sync_ok and final_ready and not background_final_sync:
        prune_checkpoints(model)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
