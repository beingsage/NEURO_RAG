#!/usr/bin/env python3
"""Occluded MNIST/CIFAR associative completion benchmark adapters.

The runner consumes a local NPZ with ``train_images`` and ``test_images``
arrays, so dataset acquisition and licensing remain explicit. It compares
fixed-feature modern-Hopfield-style retrieval, Kanerva SDM reads, and FlyHash
candidate retrieval at multiple memory sizes and occlusion levels. These are
algorithmic controls; this does not claim a paper-faithful reproduction or
vision support in the spiking multimodal model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_images(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        if "train_images" not in data or "test_images" not in data:
            raise ValueError("NPZ must contain train_images and test_images")
        train = np.asarray(data["train_images"])
        test = np.asarray(data["test_images"])
    if (train.ndim not in {3, 4} or test.ndim not in {3, 4}
            or train.shape[1:] != test.shape[1:] or len(train) == 0 or len(test) == 0):
        raise ValueError("Image arrays must be [N,H,W] or [N,H,W,C] with matching shapes")
    train = train.astype(np.float32)
    test = test.astype(np.float32)
    high = max(float(np.max(train)), float(np.max(test)))
    if high > 1.0:
        train /= high
        test /= high
    return np.clip(train, 0.0, 1.0), np.clip(test, 0.0, 1.0)


def _occlusion_mask(image_shape: Sequence[int], fraction: float, mode: str,
                    rng: np.random.RandomState) -> np.ndarray:
    height, width = int(image_shape[0]), int(image_shape[1])
    mask = np.ones((height, width), dtype=bool)
    if fraction <= 0:
        return mask
    pixels_to_hide = int(round(height * width * float(np.clip(fraction, 0.0, 0.95))))
    if mode == "block":
        side_h = max(1, int(round(np.sqrt(pixels_to_hide * height / max(1, width)))))
        side_w = max(1, int(round(pixels_to_hide / side_h)))
        side_h, side_w = min(height, side_h), min(width, side_w)
        top = int(rng.randint(0, max(1, height - side_h + 1)))
        left = int(rng.randint(0, max(1, width - side_w + 1)))
        mask[top:top + side_h, left:left + side_w] = False
    elif mode == "random":
        hidden = rng.choice(height * width, size=min(pixels_to_hide, height * width), replace=False)
        mask.reshape(-1)[hidden] = False
    else:
        raise ValueError(f"Unknown occlusion mode: {mode}")
    return mask


class ImageAssociativeAdapter:
    name = "adapter"
    description = "fixed-feature content-addressed image completion control"

    def fit(self, patterns: np.ndarray, seed: int) -> "ImageAssociativeAdapter":
        self.patterns = np.asarray(patterns, dtype=np.float32).reshape(len(patterns), -1)
        self.seed = int(seed)
        return self

    def reconstruct(self, cue: np.ndarray, visible_mask: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class ModernHopfieldImageAdapter(ImageAssociativeAdapter):
    name = "modern_hopfield_fixed_pixels"
    description = "softmax kernel retrieval over normalized visible-pixel similarity"

    def __init__(self, beta: float = 12.0):
        self.beta = float(beta)

    def reconstruct(self, cue: np.ndarray, visible_mask: np.ndarray) -> np.ndarray:
        visible = np.asarray(visible_mask, dtype=bool).reshape(-1)
        q = np.asarray(cue, dtype=np.float32).reshape(-1)
        keys = self.patterns[:, visible]
        q_visible = q[visible]
        norms = np.linalg.norm(keys, axis=1) * np.linalg.norm(q_visible)
        similarity = (keys @ q_visible) / np.maximum(norms, 1e-8)
        logits = self.beta * similarity
        logits -= float(np.max(logits)) if logits.size else 0.0
        weights = np.exp(logits)
        weights /= max(float(np.sum(weights)), 1e-12)
        return weights @ self.patterns


class KanervaSDMImageAdapter(ImageAssociativeAdapter):
    name = "kanerva_sdm_fixed_pixels"
    description = "binary hard-location writes and distance-weighted distributed pixel reads"

    def __init__(self, location_count: int = 256, active_locations: int = 16,
                 address_dim: int = 128):
        self.location_count = max(32, int(location_count))
        self.active_locations = max(1, int(active_locations))
        self.address_dim = max(64, int(address_dim))

    def fit(self, patterns: np.ndarray, seed: int) -> "KanervaSDMImageAdapter":
        super().fit(patterns, seed)
        rng = np.random.RandomState(seed + 12091)
        feature_count = self.patterns.shape[1]
        self.projection = rng.normal(0.0, 1.0 / np.sqrt(feature_count),
                                     size=(self.address_dim, feature_count)).astype(np.float32)
        self.locations = rng.randint(0, 2, size=(self.location_count, self.address_dim), dtype=np.uint8)
        self.sums = np.zeros((self.location_count, feature_count), dtype=np.float32)
        self.counts = np.zeros(self.location_count, dtype=np.float32)
        for pattern in self.patterns:
            address = self._address(pattern)
            selected, _ = self._locations(address)
            self.sums[selected] += pattern[None, :]
            self.counts[selected] += 1.0
        return self

    def _address(self, image: np.ndarray) -> np.ndarray:
        projection = self.projection @ np.asarray(image, dtype=np.float32).reshape(-1)
        return (projection >= np.median(projection)).astype(np.uint8)

    def _locations(self, address: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        distances = np.count_nonzero(self.locations != address[None, :], axis=1)
        count = min(self.active_locations, self.location_count)
        selected = np.argpartition(distances, count - 1)[:count]
        order = np.argsort(distances[selected], kind="stable")
        selected = selected[order]
        return selected, distances[selected].astype(np.float32)

    def reconstruct(self, cue: np.ndarray, visible_mask: np.ndarray) -> np.ndarray:
        mask = np.asarray(visible_mask, dtype=bool).reshape(-1)
        cue = np.asarray(cue, dtype=np.float32).reshape(-1)
        address = self._address(cue * mask)
        selected, distances = self._locations(address)
        location_values = self.sums[selected] / np.maximum(self.counts[selected, None], 1.0)
        weights = 1.0 / (1.0 + distances)
        weights /= max(float(np.sum(weights)), 1e-12)
        return weights @ location_values


class FlyHashImageAdapter(ImageAssociativeAdapter):
    name = "flyhash_image_fixed_pixels"
    description = "sparse random projection winner-take-all codes with associative candidate readout"

    def __init__(self, hash_dim: int = 512, winners: int = 24, fan_in: int = 128):
        self.hash_dim = max(64, int(hash_dim))
        self.winners = max(1, min(self.hash_dim, int(winners)))
        self.fan_in = max(1, int(fan_in))

    def fit(self, patterns: np.ndarray, seed: int) -> "FlyHashImageAdapter":
        super().fit(patterns, seed)
        rng = np.random.RandomState(seed + 8941)
        dimensions = self.patterns.shape[1]
        self.projection = np.zeros((self.hash_dim, dimensions), dtype=np.float32)
        for row in range(self.hash_dim):
            indices = rng.choice(dimensions, size=min(self.fan_in, dimensions), replace=False)
            self.projection[row, indices] = rng.choice((-1.0, 1.0), size=len(indices))
        self.codes = np.vstack([self._code(row) for row in self.patterns])
        return self

    def _code(self, vector: np.ndarray) -> np.ndarray:
        scores = self.projection @ np.asarray(vector, dtype=np.float32).reshape(-1)
        code = np.zeros(self.hash_dim, dtype=np.uint8)
        code[np.argpartition(scores, -self.winners)[-self.winners:]] = 1
        return code

    def reconstruct(self, cue: np.ndarray, visible_mask: np.ndarray) -> np.ndarray:
        visible = np.asarray(visible_mask, dtype=bool).reshape(-1)
        q = np.asarray(cue, dtype=np.float32).reshape(-1)
        query_code = self._code(q * visible)
        common = self.codes @ query_code
        union = np.maximum(1, self.codes.sum(axis=1) + query_code.sum() - common)
        scores = common / union
        best = min(8, len(scores))
        selected = np.argpartition(scores, -best)[-best:]
        selected = selected[np.argsort(scores[selected])[::-1]]
        weights = np.exp(8.0 * (scores[selected] - np.max(scores[selected])))
        weights /= max(float(weights.sum()), 1e-12)
        return weights @ self.patterns[selected]


def _metrics(reconstruction: np.ndarray, target: np.ndarray, visible_mask: np.ndarray) -> Dict[str, float]:
    prediction = np.clip(np.asarray(reconstruction, dtype=np.float32).reshape(-1), 0.0, 1.0)
    target = np.asarray(target, dtype=np.float32).reshape(-1)
    visible = np.asarray(visible_mask, dtype=bool).reshape(-1)
    hidden = ~visible
    return {
        "mse_all": float(np.mean((prediction - target) ** 2)),
        "mse_visible": float(np.mean((prediction[visible] - target[visible]) ** 2)) if np.any(visible) else 0.0,
        "mse_occluded": float(np.mean((prediction[hidden] - target[hidden]) ** 2)) if np.any(hidden) else 0.0,
    }


def run_image_completion(images_path: Path, dataset_name: str, capacities: Sequence[int],
                         occlusion_levels: Sequence[float], *, query_count: int = 128,
                         seed: int = 0, occlusion_mode: str = "block",
                         dataset_source: str = "",
                         dataset_license_status: str = "not_asserted; verify upstream terms",
                         hopfield_beta: float = 12.0, sdm_location_count: int = 256,
                         sdm_active_locations: int = 16, sdm_address_dim: int = 128,
                         flyhash_dim: int = 512, flyhash_winners: int = 24,
                         flyhash_fan_in: int = 128) -> Dict[str, Any]:
    if query_count <= 0:
        raise ValueError("query_count must be positive")
    if not capacities or not occlusion_levels:
        raise ValueError("At least one capacity and one occlusion level are required")
    if any(not 0.0 <= float(level) <= 0.95 for level in occlusion_levels):
        raise ValueError("Occlusion levels must be between 0 and 0.95")
    if hopfield_beta <= 0.0:
        raise ValueError("hopfield_beta must be positive")
    if sdm_location_count < 32 or sdm_active_locations <= 0 or sdm_address_dim < 64:
        raise ValueError("SDM requires >=32 locations, >=1 active location, and address_dim >=64")
    if flyhash_dim < 64 or flyhash_winners <= 0 or flyhash_winners > flyhash_dim or flyhash_fan_in <= 0:
        raise ValueError("FlyHash requires dim >=64, winners in [1, dim], and fan_in >=1")
    train, test = _load_images(images_path)
    train_flat, test_flat = train.reshape(len(train), -1), test.reshape(len(test), -1)
    rng = np.random.RandomState(seed)
    query_ids = rng.choice(len(test_flat), size=min(int(query_count), len(test_flat)), replace=False)
    adapters = (
        ModernHopfieldImageAdapter(beta=hopfield_beta),
        KanervaSDMImageAdapter(
            location_count=sdm_location_count,
            active_locations=sdm_active_locations,
            address_dim=sdm_address_dim,
        ),
        FlyHashImageAdapter(hash_dim=flyhash_dim, winners=flyhash_winners, fan_in=flyhash_fan_in),
    )
    results: Dict[str, Any] = {}
    for capacity in sorted(set(int(value) for value in capacities)):
        if capacity <= 0 or capacity > len(train_flat):
            raise ValueError(f"capacity must be in [1, {len(train_flat)}], got {capacity}")
        train_ids = np.random.RandomState(seed + capacity).choice(len(train_flat), size=capacity, replace=False)
        patterns = train_flat[train_ids]
        for adapter in adapters:
            fit_start = time.perf_counter()
            adapter.fit(patterns, seed)
            fit_seconds = time.perf_counter() - fit_start
            rows: Dict[str, Any] = {}
            for fraction in occlusion_levels:
                scores = []
                for query_id in query_ids:
                    mask_2d = _occlusion_mask(test.shape[1:3], float(fraction), occlusion_mode,
                                              np.random.RandomState(seed + int(query_id) * 97 + int(fraction * 10_000)))
                    if test.ndim == 4:
                        mask = np.repeat(mask_2d[:, :, None], test.shape[3], axis=2).reshape(-1)
                    else:
                        mask = mask_2d.reshape(-1)
                    target = test_flat[int(query_id)]
                    cue = target * mask
                    prediction = adapter.reconstruct(cue, mask)
                    scores.append(_metrics(prediction, target, mask))
                rows[str(float(fraction))] = {
                    key: float(np.mean([row[key] for row in scores]))
                    for key in ("mse_all", "mse_visible", "mse_occluded")
                }
                rows[str(float(fraction))]["query_count"] = int(len(scores))
            results[f"{adapter.name}|capacity={capacity}"] = {
                "description": adapter.description,
                "capacity": int(capacity),
                "fit_seconds": float(fit_seconds),
                "occlusion_mode": occlusion_mode,
                "metrics_by_occlusion_fraction": rows,
            }
    return {
        "benchmark": dataset_name,
        "dataset_file": str(images_path.resolve()),
        "dataset_sha256": _sha256(images_path),
        "dataset_provenance": {
            "source": str(dataset_source),
            "license_status": str(dataset_license_status),
        },
        "train_image_count": int(len(train)),
        "test_image_count": int(len(test)),
        "image_shape": list(train.shape[1:]),
        "seed": int(seed),
        "query_count": int(len(query_ids)),
        "capacities": sorted(set(int(value) for value in capacities)),
        "occlusion_levels": [float(value) for value in occlusion_levels],
        "adapter_configuration": {
            "modern_hopfield_beta": float(hopfield_beta),
            "sdm_location_count": int(sdm_location_count),
            "sdm_active_locations": int(sdm_active_locations),
            "sdm_address_dim": int(sdm_address_dim),
            "flyhash_dim": int(flyhash_dim),
            "flyhash_winners": int(flyhash_winners),
            "flyhash_fan_in": int(flyhash_fan_in),
        },
        "evidence_status": "algorithmic controls; current-model vision adapter and paper-faithful reproductions are not included",
        "results": results,
    }


def run_image_completion_multi_seed(
    images_path: Path,
    dataset_name: str,
    capacities: Sequence[int],
    occlusion_levels: Sequence[float],
    *,
    seeds: Sequence[int] = (0, 1, 2),
    **kwargs: Any,
) -> Dict[str, Any]:
    """Run the same image protocol over independent seeds and summarize them.

    The intervals resample seed-level means. They quantify run-to-run
    variation for this fixed dataset split; they are not population-level
    intervals over images or evidence that an adapter generalizes to another
    dataset.
    """
    seed_values = list(dict.fromkeys(int(seed) for seed in seeds))
    if not seed_values:
        raise ValueError("At least one seed is required")
    reports = [
        run_image_completion(
            images_path,
            dataset_name,
            capacities,
            occlusion_levels,
            seed=seed,
            **kwargs,
        )
        for seed in seed_values
    ]
    first = reports[0]

    def summarize(values: Sequence[float], key_seed: int) -> Dict[str, Any]:
        array = np.asarray(values, dtype=float)
        if array.size > 1:
            rng = np.random.RandomState(int(key_seed) + 31_337)
            sampled = np.mean(
                rng.choice(array, size=(4000, array.size), replace=True), axis=1
            )
            interval = [float(np.percentile(sampled, 2.5)), float(np.percentile(sampled, 97.5))]
        else:
            interval = None
        return {
            "per_seed": [float(value) for value in array],
            "mean": float(np.mean(array)) if array.size else None,
            "std": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
            "bootstrap_ci95": interval,
        }

    aggregated: Dict[str, Any] = {}
    for method_key, first_result in first["results"].items():
        condition_rows: Dict[str, Any] = {}
        for fraction_key in first_result["metrics_by_occlusion_fraction"]:
            condition_rows[fraction_key] = {}
            for metric in ("mse_all", "mse_visible", "mse_occluded"):
                per_seed_values = [
                    float(report["results"][method_key]["metrics_by_occlusion_fraction"][fraction_key][metric])
                    for report in reports
                ]
                condition_rows[fraction_key][metric] = summarize(
                    per_seed_values,
                    key_seed=sum(seed_values) + int(float(fraction_key) * 10_000),
                )
            condition_rows[fraction_key]["per_seed_query_count"] = [
                int(report["results"][method_key]["metrics_by_occlusion_fraction"][fraction_key]["query_count"])
                for report in reports
            ]
        aggregated[method_key] = {
            "description": first_result["description"],
            "capacity": first_result["capacity"],
            "occlusion_mode": first_result["occlusion_mode"],
            "fit_seconds": summarize(
                [float(report["results"][method_key]["fit_seconds"]) for report in reports],
                key_seed=sum(seed_values),
            ),
            "metrics_by_occlusion_fraction": condition_rows,
        }

    return {
        "benchmark": first["benchmark"],
        "dataset_file": first["dataset_file"],
        "dataset_sha256": first["dataset_sha256"],
        "dataset_provenance": first["dataset_provenance"],
        "train_image_count": first["train_image_count"],
        "test_image_count": first["test_image_count"],
        "image_shape": first["image_shape"],
        "seeds": seed_values,
        "queries_per_seed": [int(report["query_count"]) for report in reports],
        "capacities": first["capacities"],
        "occlusion_levels": first["occlusion_levels"],
        "adapter_configuration": first["adapter_configuration"],
        "interval_unit": "seed-level mean; fixed dataset split",
        "seed_runs": reports,
        "evidence_status": first["evidence_status"],
        "results": aggregated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="NPZ with train_images/test_images")
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), required=True)
    parser.add_argument("--capacities", type=int, nargs="+", default=(1000, 5000))
    parser.add_argument("--occlusion-levels", type=float, nargs="+", default=(0.25, 0.5, 0.75))
    parser.add_argument("--query-count", type=int, default=128)
    parser.add_argument("--dataset-source", default="",
                        help="Upstream source URL or citation recorded in the result artifact")
    parser.add_argument("--dataset-license-status", default="not_asserted; verify upstream terms",
                        help="License statement recorded verbatim; this runner does not infer legal terms")
    parser.add_argument("--seeds", type=int, nargs="+", default=(0, 1, 2),
                        help="Independent run seeds; intervals summarize seed-level means")
    parser.add_argument("--seed", type=int, default=None,
                        help="Compatibility option for a single-seed run; overrides --seeds")
    parser.add_argument("--occlusion-mode", choices=("block", "random"), default="block")
    parser.add_argument("--hopfield-beta", type=float, default=12.0)
    parser.add_argument("--sdm-locations", type=int, default=256)
    parser.add_argument("--sdm-active-locations", type=int, default=16)
    parser.add_argument("--sdm-address-dim", type=int, default=128)
    parser.add_argument("--flyhash-dim", type=int, default=512)
    parser.add_argument("--flyhash-winners", type=int, default=24)
    parser.add_argument("--flyhash-fan-in", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = (args.seed,) if args.seed is not None else tuple(args.seeds)
    report = run_image_completion_multi_seed(args.images, args.dataset, args.capacities,
                                  args.occlusion_levels, seeds=seeds, query_count=args.query_count,
                                  occlusion_mode=args.occlusion_mode,
                                  dataset_source=args.dataset_source,
                                  dataset_license_status=args.dataset_license_status,
                                  hopfield_beta=args.hopfield_beta,
                                  sdm_location_count=args.sdm_locations,
                                  sdm_active_locations=args.sdm_active_locations,
                                  sdm_address_dim=args.sdm_address_dim,
                                  flyhash_dim=args.flyhash_dim,
                                  flyhash_winners=args.flyhash_winners,
                                  flyhash_fan_in=args.flyhash_fan_in)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "benchmark": args.dataset,
                      "systems": len(report["results"])}))


if __name__ == "__main__":
    main()
