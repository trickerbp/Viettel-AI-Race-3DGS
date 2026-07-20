"""Evaluate Graphdeco holdout renders and rank scene/profile candidates."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def psnr(prediction: np.ndarray, target: np.ndarray) -> float:
    mse = float(np.mean((prediction - target) ** 2))
    return 100.0 if mse <= 1e-12 else -10.0 * math.log10(mse)


def ssim(prediction: np.ndarray, target: np.ndarray) -> float:
    try:
        from skimage.metrics import structural_similarity

        return float(structural_similarity(target, prediction, channel_axis=2, data_range=1.0))
    except ImportError:
        # Global SSIM fallback is less precise than windowed SSIM but keeps CPU checks usable.
        c1, c2 = 0.01**2, 0.03**2
        values = []
        for channel in range(3):
            x = prediction[..., channel]
            y = target[..., channel]
            mux, muy = float(x.mean()), float(y.mean())
            varx, vary = float(x.var()), float(y.var())
            covariance = float(((x - mux) * (y - muy)).mean())
            values.append(((2 * mux * muy + c1) * (2 * covariance + c2)) / ((mux**2 + muy**2 + c1) * (varx + vary + c2)))
        return float(np.mean(values))


def lpips_scores(pairs: list[tuple[np.ndarray, np.ndarray]], net: str) -> list[float]:
    try:
        import lpips
        import torch
    except ImportError as exc:
        raise SystemExit(
            "LPIPS requested but torch/lpips is missing; install requirements-gpu.txt or omit --lpips"
        ) from exc
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = lpips.LPIPS(net=net).to(device).eval()
    output: list[float] = []
    with torch.inference_mode():
        for prediction, target in pairs:
            tensors = []
            for array in (prediction, target):
                tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)
                tensors.append(tensor * 2.0 - 1.0)
            output.append(float(model(tensors[0], tensors[1]).item()))
    return output


def official_score(psnr_value: float, ssim_value: float, lpips_value: float, psnr_max: float = 50.0) -> float:
    """Round-1 score published by the organizer."""
    psnr_norm = min(max(psnr_value / psnr_max, 0.0), 1.0)
    perceptual = 1.0 - min(max(lpips_value, 0.0), 1.0)
    return 0.4 * perceptual + 0.3 * ssim_value + 0.3 * psnr_norm


def latest_render_set(model_path: Path) -> Path:
    test_path = model_path / "test"
    candidates: list[tuple[int, Path]] = []
    for item in test_path.glob("ours_*"):
        try:
            iteration = int(item.name.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        if (item / "renders").is_dir() and (item / "gt").is_dir():
            candidates.append((iteration, item))
    if not candidates:
        raise FileNotFoundError(f"No test/ours_*/renders + gt found in {model_path}")
    return max(candidates, key=lambda pair: pair[0])[1]


def evaluate_model(
    model_path: Path,
    with_lpips: bool,
    lpips_net: str,
    psnr_max: float,
) -> dict:
    render_set = latest_render_set(model_path)
    render_dir = render_set / "renders"
    gt_dir = render_set / "gt"
    names = sorted(path.name for path in render_dir.iterdir() if path.is_file() and (gt_dir / path.name).exists())
    if not names:
        raise ValueError(f"No matching render/GT images in {render_set}")

    arrays: list[tuple[np.ndarray, np.ndarray]] = []
    rows: list[dict] = []
    for name in names:
        prediction = read_rgb(render_dir / name)
        target = read_rgb(gt_dir / name)
        if prediction.shape != target.shape:
            raise ValueError(f"Shape mismatch for {name}: render={prediction.shape}, gt={target.shape}")
        arrays.append((prediction, target))
        rows.append({"name": name, "psnr": psnr(prediction, target), "ssim": ssim(prediction, target)})

    if with_lpips:
        for row, value in zip(rows, lpips_scores(arrays, lpips_net)):
            row["lpips"] = value

    mean_psnr = float(np.mean([row["psnr"] for row in rows]))
    mean_ssim = float(np.mean([row["ssim"] for row in rows]))
    mean_lpips = float(np.mean([row["lpips"] for row in rows])) if with_lpips else None
    if mean_lpips is None:
        # Preserve a useful fallback when LPIPS dependencies are unavailable.
        selection_score = 0.5 * min(mean_psnr / psnr_max, 1.0) + 0.5 * mean_ssim
    else:
        selection_score = official_score(mean_psnr, mean_ssim, mean_lpips, psnr_max)
    result = {
        "model": str(model_path),
        "render_set": str(render_set),
        "count": len(rows),
        "psnr": mean_psnr,
        "ssim": mean_ssim,
        "lpips": mean_lpips,
        "selection_score": selection_score,
        "per_view": rows,
    }
    (model_path / "holdout_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--lpips", action="store_true", help="Also compute LPIPS; slower and downloads model weights once")
    parser.add_argument("--lpips-net", choices=["alex", "vgg"], default="alex")
    parser.add_argument("--psnr-max", type=float, default=50.0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.psnr_max <= 0:
        raise SystemExit("Invalid PSNR normalization/weight")
    results = [
        evaluate_model(
            path.expanduser().resolve(),
            args.lpips,
            args.lpips_net,
            args.psnr_max,
        )
        for path in args.models
    ]
    results.sort(key=lambda item: (item["selection_score"], item["psnr"], item["ssim"]), reverse=True)
    summary = {"best_model": results[0]["model"], "ranking": results}
    output = args.output or (Path.cwd() / "holdout_ranking.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for rank, item in enumerate(results, start=1):
        lpips_text = "" if item["lpips"] is None else f" LPIPS={item['lpips']:.5f}"
        print(f"{rank:>2}. {item['model']} PSNR={item['psnr']:.4f} SSIM={item['ssim']:.5f}{lpips_text} score={item['selection_score']:.6f}")
    print(f"Saved ranking: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
