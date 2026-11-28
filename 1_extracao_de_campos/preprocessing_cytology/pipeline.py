"""Cytology-oriented WSI patch extraction.

Unlike the histology pipeline, this module does not try to find a continuous tissue
region. Cytology material can consist of isolated cells, so a permissive thumbnail
screen is followed by a stricter content test on every candidate patch.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple

import cv2
import numpy as np
import yaml
from openslide import OpenSlide
from PIL import Image, ImageDraw


@dataclass(frozen=True)
class CytologyConfig:
    wsi_path: Path
    output_path: Path
    patch_size: int = 1024
    target_mpp: float = 0.25
    slide_mpp: Optional[float] = None
    thumbnail_max_size: int = 8192
    thumbnail_min_color_fraction: float = 0.00002
    min_foreground_fraction: float = 0.00025
    min_dark_fraction: float = 0.00002
    saturation_threshold: int = 12
    white_threshold: int = 245
    dark_threshold: int = 210
    qc_patch_size: int = 256
    overwrite: bool = False

    @classmethod
    def from_dict(cls, values: Dict[str, Any], base_dir: Optional[Path] = None) -> "CytologyConfig":
        values = dict(values)
        base_dir = (base_dir or Path.cwd()).resolve()
        for key in ("wsi_path", "output_path"):
            if key not in values:
                raise ValueError(f"Missing required configuration key: {key}")
            path = Path(values[key])
            values[key] = (base_dir / path).resolve() if not path.is_absolute() else path.resolve()
        config = cls(**values)
        config.validate()
        return config

    def validate(self) -> None:
        if not self.wsi_path.is_file():
            raise FileNotFoundError(f"WSI not found: {self.wsi_path}")
        if self.patch_size <= 0 or self.qc_patch_size <= 0:
            raise ValueError("patch_size and qc_patch_size must be positive")
        if self.target_mpp <= 0 or (self.slide_mpp is not None and self.slide_mpp <= 0):
            raise ValueError("MPP values must be positive")
        for name in ("thumbnail_min_color_fraction", "min_foreground_fraction", "min_dark_fraction"):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")


class CytologyPreprocessor:
    def __init__(self, config: CytologyConfig):
        self.config = config

    def run(self, dry_run: bool = False) -> Dict[str, Any]:
        slide = OpenSlide(str(self.config.wsi_path))
        try:
            base_mpp = self._get_base_mpp(slide)
            geometry = self._geometry(slide, base_mpp)
            slide_dir = self.config.output_path / self.config.wsi_path.stem
            self._prepare_output(slide_dir)
            thumbnail = self._thumbnail(slide)
            candidates, candidate_map = self._candidate_grid(thumbnail, geometry)
            qc_dir = slide_dir / "qc"
            qc_dir.mkdir(parents=True, exist_ok=True)
            thumbnail.save(qc_dir / "thumbnail.png")
            self._save_grid_overlay(thumbnail, candidate_map, qc_dir / "candidate_grid.png")

            records = []
            kept_map = np.zeros_like(candidate_map, dtype=bool)
            if not dry_run:
                (slide_dir / "patches").mkdir(parents=True, exist_ok=True)
                (slide_dir / "metadata").mkdir(parents=True, exist_ok=True)
                for index, (row, col) in enumerate(candidates, start=1):
                    patch, valid_width, valid_height = self._read_patch(slide, row, col, geometry)
                    metrics = self._content_metrics(patch, valid_width, valid_height)
                    keep = (
                        metrics["foreground_fraction"] >= self.config.min_foreground_fraction
                        or metrics["dark_fraction"] >= self.config.min_dark_fraction
                    )
                    if not keep:
                        continue
                    kept_map[row, col] = True
                    record = self._save_patch(slide_dir, patch, row, col, valid_width, valid_height, metrics, geometry)
                    records.append(record)
                    if index % 250 == 0:
                        print(f"Examined {index}/{len(candidates)} candidates; kept {len(records)}", end="\r")
            self._save_grid_overlay(thumbnail, kept_map, qc_dir / "kept_grid.png")
            summary = self._save_indexes(slide_dir, records, candidates, geometry, base_mpp, dry_run)
            return summary
        finally:
            slide.close()

    def _get_base_mpp(self, slide: OpenSlide) -> float:
        raw = slide.properties.get("openslide.mpp-x")
        if raw is not None:
            return float(raw)
        if self.config.slide_mpp is not None:
            return self.config.slide_mpp
        raise ValueError("WSI has no openslide.mpp-x metadata; set slide_mpp in the config")

    def _geometry(self, slide: OpenSlide, base_mpp: float) -> Dict[str, Any]:
        width0, height0 = slide.dimensions
        scale = self.config.target_mpp / base_mpp
        read_size0 = max(1, int(round(self.config.patch_size * scale)))
        # Decode from the pyramid level nearest to the desired MPP. Coordinates
        # remain in level 0, while decoding substantially fewer source pixels.
        level = min(
            range(slide.level_count),
            key=lambda item: abs(math.log(float(slide.level_downsamples[item]) / scale)),
        )
        level_downsample = float(slide.level_downsamples[level])
        read_size_level = max(1, int(round(read_size0 / level_downsample)))
        cols = math.ceil(width0 / read_size0)
        rows = math.ceil(height0 / read_size0)
        return {
            "width_level0": width0,
            "height_level0": height0,
            "base_mpp": base_mpp,
            "target_mpp": self.config.target_mpp,
            "scale_level0_per_output_pixel": scale,
            "read_size_level0": read_size0,
            "read_level": level,
            "read_level_downsample": level_downsample,
            "read_size_at_level": read_size_level,
            "rows": rows,
            "cols": cols,
            "patch_size": self.config.patch_size,
            "overlap": 0,
        }

    def _prepare_output(self, slide_dir: Path) -> None:
        self.config.output_path.mkdir(parents=True, exist_ok=True)
        if slide_dir.exists():
            if not self.config.overwrite:
                raise FileExistsError(f"Output already exists: {slide_dir}. Use overwrite: true to replace it.")
            shutil.rmtree(slide_dir)
        slide_dir.mkdir(parents=True)

    def _thumbnail(self, slide: OpenSlide) -> Image.Image:
        width, height = slide.dimensions
        factor = min(1.0, self.config.thumbnail_max_size / max(width, height))
        size = (max(1, round(width * factor)), max(1, round(height * factor)))
        return slide.get_thumbnail(size).convert("RGB")

    def _foreground_masks(self, rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        saturation = hsv[..., 1]
        value = hsv[..., 2]
        far_from_white = np.min(rgb, axis=2) < self.config.white_threshold
        colored = (saturation >= self.config.saturation_threshold) & far_from_white
        dark = value <= self.config.dark_threshold
        return colored | dark, dark

    def _candidate_grid(self, thumbnail: Image.Image, geometry: Dict[str, Any]) -> Tuple[list[Tuple[int, int]], np.ndarray]:
        rgb = np.asarray(thumbnail)
        foreground, _ = self._foreground_masks(rgb)
        integral = cv2.integral(foreground.astype(np.uint8))
        thumb_h, thumb_w = foreground.shape
        candidates = []
        selected = np.zeros((geometry["rows"], geometry["cols"]), dtype=bool)
        for row in range(geometry["rows"]):
            y0, y1 = self._thumb_bounds(row, geometry["read_size_level0"], geometry["height_level0"], thumb_h)
            for col in range(geometry["cols"]):
                x0, x1 = self._thumb_bounds(col, geometry["read_size_level0"], geometry["width_level0"], thumb_w)
                count = self._integral_sum(integral, x0, y0, x1, y1)
                fraction = count / max(1, (x1 - x0) * (y1 - y0))
                if fraction >= self.config.thumbnail_min_color_fraction:
                    candidates.append((row, col))
                    selected[row, col] = True
        return candidates, selected

    @staticmethod
    def _thumb_bounds(index: int, step0: int, full0: int, thumb: int) -> Tuple[int, int]:
        start = min(thumb - 1, int(math.floor(index * step0 * thumb / full0)))
        end = min(thumb, max(start + 1, int(math.ceil((index + 1) * step0 * thumb / full0))))
        return start, end

    @staticmethod
    def _integral_sum(integral: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> int:
        return int(integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0])

    def _read_patch(self, slide: OpenSlide, row: int, col: int, geometry: Dict[str, Any]) -> Tuple[Image.Image, int, int]:
        read_size0 = geometry["read_size_level0"]
        read_size_level = geometry["read_size_at_level"]
        x0, y0 = col * read_size0, row * read_size0
        valid0_w = max(0, min(read_size0, geometry["width_level0"] - x0))
        valid0_h = max(0, min(read_size0, geometry["height_level0"] - y0))
        region_rgba = slide.read_region(
            (x0, y0), geometry["read_level"], (read_size_level, read_size_level)
        ).convert("RGBA")
        # OpenSlide represents out-of-slide pixels as transparent. Composite them
        # onto white so edge padding is not mistaken for dark cellular material.
        region = Image.new("RGBA", region_rgba.size, (255, 255, 255, 255))
        region.alpha_composite(region_rgba)
        patch = region.convert("RGB").resize(
            (self.config.patch_size, self.config.patch_size),
            getattr(Image, "Resampling", Image).LANCZOS,
        )
        valid_width = min(self.config.patch_size, math.ceil(valid0_w / read_size0 * self.config.patch_size))
        valid_height = min(self.config.patch_size, math.ceil(valid0_h / read_size0 * self.config.patch_size))
        return patch, valid_width, valid_height

    def _content_metrics(self, patch: Image.Image, valid_width: int, valid_height: int) -> Dict[str, float]:
        preview = patch.copy()
        preview.thumbnail(
            (self.config.qc_patch_size, self.config.qc_patch_size),
            getattr(Image, "Resampling", Image).BILINEAR,
        )
        rgb = np.asarray(preview)
        foreground, dark = self._foreground_masks(rgb)
        valid_preview_w = max(1, math.ceil(valid_width / self.config.patch_size * rgb.shape[1]))
        valid_preview_h = max(1, math.ceil(valid_height / self.config.patch_size * rgb.shape[0]))
        foreground = foreground[:valid_preview_h, :valid_preview_w]
        dark = dark[:valid_preview_h, :valid_preview_w]
        return {
            "foreground_fraction": float(np.mean(foreground)),
            "dark_fraction": float(np.mean(dark)),
            "mean_brightness": float(np.mean(cv2.cvtColor(rgb[:valid_preview_h, :valid_preview_w], cv2.COLOR_RGB2GRAY)) / 255.0),
        }

    def _save_patch(self, slide_dir: Path, patch: Image.Image, row: int, col: int, valid_width: int,
                    valid_height: int, metrics: Dict[str, float], geometry: Dict[str, Any]) -> Dict[str, Any]:
        stem = self.config.wsi_path.stem
        filename = f"{stem}_{row}_{col}.png"
        x0, y0 = col * geometry["read_size_level0"], row * geometry["read_size_level0"]
        record = {
            "filename": filename,
            "row": row,
            "col": col,
            "x_level0": x0,
            "y_level0": y0,
            "valid_width": valid_width,
            "valid_height": valid_height,
            "target_mpp": self.config.target_mpp,
            **metrics,
        }
        # Low PNG compression keeps the pixels lossless and is much faster for
        # large WSI batches than Pillow's expensive optimize pass.
        patch.save(slide_dir / "patches" / filename, compress_level=1)
        with (slide_dir / "metadata" / f"{Path(filename).stem}.yaml").open("w", encoding="utf-8") as stream:
            yaml.safe_dump(record, stream, sort_keys=False)
        return record

    def _save_grid_overlay(self, thumbnail: Image.Image, grid: np.ndarray, path: Path) -> None:
        overlay = thumbnail.copy()
        draw = ImageDraw.Draw(overlay, "RGBA")
        rows, cols = grid.shape
        for row, col in zip(*np.nonzero(grid)):
            x0, x1 = col * overlay.width / cols, (col + 1) * overlay.width / cols
            y0, y1 = row * overlay.height / rows, (row + 1) * overlay.height / rows
            draw.rectangle((x0, y0, x1, y1), outline=(255, 0, 0, 210), fill=(255, 0, 0, 28), width=1)
        overlay.thumbnail((2048, 2048), getattr(Image, "Resampling", Image).LANCZOS)
        overlay.save(path)

    def _save_indexes(self, slide_dir: Path, records: list[Dict[str, Any]], candidates: Iterable[Tuple[int, int]],
                      geometry: Dict[str, Any], base_mpp: float, dry_run: bool) -> Dict[str, Any]:
        candidates = list(candidates)
        summary = {
            "slide_name": self.config.wsi_path.stem,
            "wsi_path": str(self.config.wsi_path),
            "dry_run": dry_run,
            "total_grid_patches": geometry["rows"] * geometry["cols"],
            "candidate_patches": len(candidates),
            "kept_patches": len(records),
            "base_mpp": base_mpp,
            **geometry,
            "selection": {
                "thumbnail_min_color_fraction": self.config.thumbnail_min_color_fraction,
                "min_foreground_fraction": self.config.min_foreground_fraction,
                "min_dark_fraction": self.config.min_dark_fraction,
                "saturation_threshold": self.config.saturation_threshold,
                "white_threshold": self.config.white_threshold,
                "dark_threshold": self.config.dark_threshold,
            },
        }
        with (slide_dir / "metadata.yaml").open("w", encoding="utf-8") as stream:
            yaml.safe_dump(summary, stream, sort_keys=False)
        with (slide_dir / "patch_metadata.json").open("w", encoding="utf-8") as stream:
            json.dump(records, stream, indent=2)
        with (slide_dir / "patches.csv").open("w", newline="", encoding="utf-8") as stream:
            fields = list(records[0]) if records else ["filename", "row", "col"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        serializable_config = {key: str(value) if isinstance(value, Path) else value for key, value in asdict(self.config).items()}
        with (slide_dir / "config.yaml").open("w", encoding="utf-8") as stream:
            yaml.safe_dump(serializable_config, stream, sort_keys=False)
        return summary
