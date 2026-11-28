"""Command-line entry point for cytology WSI patch extraction."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from preprocessing_cytology.pipeline import CytologyConfig, CytologyPreprocessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract non-overlapping, cell-containing patches from cytology WSIs."
    )
    parser.add_argument("--config", type=Path, required=True, help="YAML configuration file")
    parser.add_argument("--wsi", type=Path, help="Override wsi_path from the YAML file")
    parser.add_argument("--output", type=Path, help="Override output_path from the YAML file")
    parser.add_argument("--overwrite", action="store_true", help="Replace this slide's output")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Select candidate patches and write QC images, but do not extract PNG patches",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.config.open("r", encoding="utf-8") as stream:
        values = yaml.safe_load(stream) or {}
    if args.wsi is not None:
        values["wsi_path"] = str(args.wsi.resolve())  # relativo a pasta atual
    if args.output is not None:
        values["output_path"] = str(args.output.resolve())
    if args.overwrite:
        values["overwrite"] = True
    config = CytologyConfig.from_dict(values, base_dir=args.config.parent)
    summary = CytologyPreprocessor(config).run(dry_run=args.dry_run)
    print(
        f"Finished {summary['slide_name']}: {summary['kept_patches']}/"
        f"{summary['candidate_patches']} candidate patches kept "
        f"({summary['total_grid_patches']} in the complete grid)."
    )


if __name__ == "__main__":
    main()
