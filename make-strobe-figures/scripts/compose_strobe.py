#!/usr/bin/env python3
"""Compose ordered image/mask layers from a JSON strobe manifest."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image


def resolve(base: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else base / path


def load_rgba(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGBA")


def load_mask(path: Path, size: tuple[int, int], opacity: float) -> Image.Image:
    if not 0.0 <= opacity <= 1.0:
        raise ValueError(f"opacity must be in [0, 1], got {opacity}")
    with Image.open(path) as image:
        mask = image.convert("L")
    if mask.size != size:
        raise ValueError(f"mask {path} is {mask.size}, expected {size}")
    if opacity < 1.0:
        mask = mask.point(lambda value: round(value * opacity))
    return mask


def composite_shifted(
    canvas: Image.Image,
    layer: Image.Image,
    dx: int,
    dy: int,
) -> None:
    width, height = canvas.size
    source_x0, source_y0 = max(0, -dx), max(0, -dy)
    source_x1, source_y1 = min(width, width - dx), min(height, height - dy)
    if source_x1 <= source_x0 or source_y1 <= source_y0:
        return
    canvas.alpha_composite(
        layer,
        (max(0, dx), max(0, dy)),
        (source_x0, source_y0, source_x1, source_y1),
    )


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit("usage: compose_strobe.py MANIFEST.json")
    manifest_path = Path(sys.argv[1]).resolve()
    base = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())

    background_value = manifest.get("background")
    if background_value is None:
        canvas_size = manifest.get("canvas_size")
        if not canvas_size or len(canvas_size) != 2:
            raise ValueError("transparent compositions require canvas_size: [width, height]")
        canvas = Image.new("RGBA", tuple(map(int, canvas_size)), (0, 0, 0, 0))
    else:
        canvas = load_rgba(resolve(base, background_value))

    for index, spec in enumerate(manifest.get("layers", [])):
        image_path = resolve(base, spec["image"])
        mask_path = resolve(base, spec["mask"])
        layer = load_rgba(image_path)
        if layer.size != canvas.size:
            raise ValueError(
                f"layer {index} image {image_path} is {layer.size}, expected {canvas.size}"
            )
        mask = load_mask(mask_path, canvas.size, float(spec.get("opacity", 1.0)))
        layer.putalpha(mask)
        dx, dy = int(spec.get("dx", 0)), int(spec.get("dy", 0))
        composite_shifted(canvas, layer, dx, dy)

    crop = manifest.get("crop")
    if crop is not None:
        if len(crop) != 4:
            raise ValueError("crop must be [x0, y0, x1, y1]")
        canvas = canvas.crop(tuple(map(int, crop)))
    output_size = manifest.get("size")
    if output_size is not None:
        if len(output_size) != 2:
            raise ValueError("size must be [width, height]")
        canvas = canvas.resize(tuple(map(int, output_size)), Image.Resampling.LANCZOS)

    output = resolve(base, manifest["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, optimize=True)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
