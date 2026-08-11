#!/usr/bin/env python3
"""Export Metric3Dv2 surface-normal visualizations from RGB images."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
MODEL_CHOICES = (
    "metric3d_vit_small",
    "metric3d_vit_large",
    "metric3d_vit_giant2",
)
IMAGENET_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGENET_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="RGB image or directory of RGB images",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=MODEL_CHOICES, default=MODEL_CHOICES[0])
    parser.add_argument(
        "--input-mode",
        choices=("rgb", "grayscale"),
        default="rgb",
        help="grayscale replicates one channel into the model's three-channel input",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="PyTorch device, for example cuda, cuda:0, or cpu",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        nargs=2,
        metavar=("HEIGHT", "WIDTH"),
        default=(616, 1064),
        help="padded model input size; each dimension must be divisible by 14",
    )
    parser.add_argument(
        "--normal-encoding",
        choices=("metric3d", "d2nt"),
        default="metric3d",
        help="metric3d uses RGB=(normal+1)/2; d2nt uses RGB=(1-normal)/2",
    )
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--preserve-names",
        action="store_true",
        help="use source stems in outputs; default output IDs are anonymous",
    )
    parser.add_argument(
        "--include-input-hash",
        action="store_true",
        help="include source SHA-256 values in manifests; omitted by default",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_images(input_path: Path, recursive: bool) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"unsupported input image extension: {input_path.suffix}")
        return [input_path]
    if not input_path.is_dir():
        raise ValueError("--input must be an existing image or directory")

    candidates = input_path.rglob("*") if recursive else input_path.iterdir()
    return sorted(
        path
        for path in candidates
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def make_output_ids(paths: list[Path], preserve_names: bool) -> list[str]:
    if preserve_names:
        output_ids = [path.stem for path in paths]
    else:
        output_ids = [f"frame_{index:06d}" for index in range(1, len(paths) + 1)]
    if len(output_ids) != len(set(output_ids)):
        raise ValueError("duplicate output names; omit --preserve-names or rename inputs")
    return output_ids


def read_input(path: Path, input_mode: str) -> np.ndarray:
    read_mode = cv2.IMREAD_COLOR if input_mode == "rgb" else cv2.IMREAD_GRAYSCALE
    image = cv2.imread(str(path), read_mode)
    if image is None:
        raise ValueError("an input image could not be decoded")
    if input_mode == "grayscale":
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image


def prepare_input(
    image_bgr: np.ndarray,
    input_size: tuple[int, int],
    device: torch.device,
) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    source_height, source_width = image_rgb.shape[:2]
    target_height, target_width = input_size
    scale = min(target_height / source_height, target_width / source_width)
    resized_width = max(1, int(source_width * scale))
    resized_height = max(1, int(source_height * scale))
    resized = cv2.resize(
        image_rgb,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )

    pad_height = target_height - resized_height
    pad_width = target_width - resized_width
    pad_top = pad_height // 2
    pad_bottom = pad_height - pad_top
    pad_left = pad_width // 2
    pad_right = pad_width - pad_left
    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=IMAGENET_MEAN.tolist(),
    )

    tensor = torch.from_numpy(padded.transpose(2, 0, 1)).float()
    mean = torch.from_numpy(IMAGENET_MEAN)[:, None, None]
    std = torch.from_numpy(IMAGENET_STD)[:, None, None]
    tensor = ((tensor - mean) / std)[None].to(device)
    return tensor, (pad_top, pad_bottom, pad_left, pad_right)


def crop_padding(
    tensor: torch.Tensor,
    padding: tuple[int, int, int, int],
) -> torch.Tensor:
    pad_top, pad_bottom, pad_left, pad_right = padding
    height_end = tensor.shape[-2] - pad_bottom if pad_bottom else tensor.shape[-2]
    width_end = tensor.shape[-1] - pad_right if pad_right else tensor.shape[-1]
    return tensor[..., pad_top:height_end, pad_left:width_end]


def infer_normals(
    model: torch.nn.Module,
    image_bgr: np.ndarray,
    input_size: tuple[int, int],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    model_input, padding = prepare_input(image_bgr, input_size, device)
    started_at = time.perf_counter()
    with torch.inference_mode():
        _, _, output = model.inference({"input": model_input})
    elapsed = time.perf_counter() - started_at

    if "prediction_normal" not in output:
        raise RuntimeError("the selected model did not return surface normals")
    prediction = crop_padding(output["prediction_normal"], padding)
    source_size = image_bgr.shape[:2]
    normals = F.interpolate(
        prediction[:, :3],
        size=source_size,
        mode="bilinear",
        align_corners=True,
    )
    normals = F.normalize(normals, dim=1, eps=1.0e-8)
    confidence = F.interpolate(
        prediction[:, 3:4],
        size=source_size,
        mode="bilinear",
        align_corners=True,
    )
    normals_array = normals[0].permute(1, 2, 0).float().cpu().numpy()
    confidence_array = confidence[0, 0].float().cpu().numpy()
    return normals_array, confidence_array, elapsed


def make_normal_image(normals: np.ndarray, encoding: str) -> np.ndarray:
    safe = np.nan_to_num(normals, nan=0.0, posinf=0.0, neginf=0.0)
    valid = np.isfinite(normals).all(axis=2) & (np.linalg.norm(safe, axis=2) > 0.5)
    display_normals = safe if encoding == "metric3d" else -safe
    rgb = np.clip((display_normals + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
    rgb[~valid] = 0
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def make_confidence_image(
    confidence: np.ndarray,
) -> tuple[np.ndarray, tuple[float, float]]:
    finite = np.isfinite(confidence)
    if not np.any(finite):
        raise ValueError("normal confidence contains no finite values")
    lower, upper = np.quantile(confidence[finite], (0.01, 0.99))
    scale = 255.0 / max(float(upper - lower), 1.0e-8)
    gray = np.zeros(confidence.shape, dtype=np.uint8)
    gray[finite] = np.clip((confidence[finite] - lower) * scale, 0.0, 255.0)
    color = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    color[~finite] = 0
    return color, (float(lower), float(upper))


def add_label(image: np.ndarray, text: str) -> np.ndarray:
    output = image.copy()
    cv2.rectangle(output, (0, 0), (min(output.shape[1], 440), 32), (0, 0, 0), -1)
    cv2.putText(
        output,
        text,
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return output


def write_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError("failed to write an output image")


def output_paths(output_dir: Path, output_id: str) -> dict[str, Path]:
    return {
        "normal_map": output_dir / "normal_maps" / f"{output_id}_normal.png",
        "normal_array": output_dir / "normal_arrays" / f"{output_id}_normal.npy",
        "confidence_map": (
            output_dir / "confidence_maps" / f"{output_id}_normal_confidence.png"
        ),
        "summary": output_dir / "summary_images" / f"{output_id}_summary.png",
        "manifest": output_dir / "manifests" / f"{output_id}_manifest.json",
    }


def ensure_outputs_are_available(
    all_output_paths: list[dict[str, Path]],
    summary_manifest: Path,
    overwrite: bool,
) -> None:
    if overwrite:
        return
    existing = [path for paths in all_output_paths for path in paths.values() if path.exists()]
    if summary_manifest.exists():
        existing.append(summary_manifest)
    if existing:
        raise FileExistsError("output files already exist; use --overwrite to replace them")


def relative_outputs(paths: dict[str, Path], output_dir: Path) -> dict[str, str]:
    return {
        name: path.relative_to(output_dir).as_posix()
        for name, path in paths.items()
        if name != "manifest"
    }


def main() -> int:
    args = parse_args()
    input_size = tuple(args.input_size)
    if any(dimension <= 0 or dimension % 14 for dimension in input_size):
        raise ValueError("--input-size dimensions must be positive multiples of 14")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive")

    paths = find_images(args.input, args.recursive)
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths:
        raise ValueError("no supported RGB images were found")
    output_ids = make_output_ids(paths, args.preserve_names)
    all_output_paths = [
        output_paths(args.output_dir, output_id) for output_id in output_ids
    ]
    summary_manifest = args.output_dir / "manifests" / "summary_manifest.json"
    ensure_outputs_are_available(
        all_output_paths,
        summary_manifest,
        args.overwrite,
    )

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    model = torch.hub.load(
        str(PROJECT_ROOT),
        args.model,
        source="local",
        pretrain=True,
    ).to(device)
    model.eval()

    for paths_for_frame in all_output_paths:
        for path in paths_for_frame.values():
            path.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, object]] = []
    for input_path, output_id, paths_for_frame in zip(
        paths,
        output_ids,
        all_output_paths,
        strict=True,
    ):
        image_bgr = read_input(input_path, args.input_mode)
        normals, confidence, elapsed = infer_normals(
            model,
            image_bgr,
            input_size,
            device,
        )
        normal_image = make_normal_image(normals, args.normal_encoding)
        confidence_image, confidence_limits = make_confidence_image(confidence)
        summary_image = cv2.hconcat(
            [
                add_label(
                    image_bgr,
                    "RGB input" if args.input_mode == "rgb" else "Grayscale/IR input",
                ),
                add_label(normal_image, f"Metric3Dv2 normal ({args.normal_encoding})"),
                add_label(confidence_image, "Normal confidence"),
            ]
        )

        write_image(paths_for_frame["normal_map"], normal_image)
        np.save(paths_for_frame["normal_array"], normals.astype(np.float32))
        write_image(paths_for_frame["confidence_map"], confidence_image)
        write_image(paths_for_frame["summary"], summary_image)

        finite = np.isfinite(normals).all(axis=2)
        lengths = np.linalg.norm(normals[finite], axis=1)
        record: dict[str, object] = {
            "output_id": output_id,
            "input_size_wh": [image_bgr.shape[1], image_bgr.shape[0]],
            "input_mode": args.input_mode,
            "model": args.model,
            "model_input_size_hw": list(input_size),
            "device_type": device.type,
            "normal_encoding": (
                "RGB=(normal+1)/2"
                if args.normal_encoding == "metric3d"
                else "RGB=(1-normal)/2"
            ),
            "finite_normals": int(np.count_nonzero(finite)),
            "mean_normal_length": float(np.mean(lengths)),
            "confidence_visualization_limits": list(confidence_limits),
            "inference_seconds": elapsed,
            "outputs": relative_outputs(paths_for_frame, args.output_dir),
        }
        if args.preserve_names:
            record["input_name"] = input_path.name
        if args.include_input_hash:
            record["input_sha256"] = sha256(input_path)
        paths_for_frame["manifest"].write_text(
            json.dumps(record, indent=2) + "\n",
            encoding="utf-8",
        )
        records.append(record)
        print(
            json.dumps(
                {
                    "output_id": output_id,
                    "inference_seconds": elapsed,
                    "finite_normals": record["finite_normals"],
                }
            )
        )

    summary_manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_names_preserved": args.preserve_names,
                "records": records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"processed={len(records)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
