#!/usr/bin/env python3
"""Batch-crop PNG isometric tile images to a perfect diamond shape."""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


def detect_and_remove_background(img: Image.Image, tolerance: int) -> Image.Image:
    """Convert solid-color backgrounds to transparency.

    If the image already has a transparent background (majority of corner pixels
    are transparent), return it as-is converted to RGBA. Otherwise treat the
    dominant corner color as background and knock it out.
    """
    img = img.convert("RGBA")
    data = np.array(img)

    corners = [
        data[0, 0],
        data[0, -1],
        data[-1, 0],
        data[-1, -1],
    ]

    transparent_corners = sum(1 for c in corners if c[3] < 128)
    if transparent_corners >= 3:
        return img

    bg_color = corners[0][:3].astype(int)

    rgb = data[:, :, :3].astype(int)
    diff = np.abs(rgb - bg_color)
    mask = np.all(diff <= tolerance, axis=2)

    data[mask, 3] = 0
    return Image.fromarray(data)


def find_content_bbox(img: Image.Image) -> tuple[int, int, int, int] | None:
    """Return (left, top, right, bottom) bounding box of non-transparent pixels."""
    data = np.array(img)
    alpha = data[:, :, 3]
    rows = np.any(alpha > 0, axis=1)
    cols = np.any(alpha > 0, axis=0)

    if not rows.any():
        return None

    top, bottom = np.where(rows)[0][[0, -1]]
    left, right = np.where(cols)[0][[0, -1]]
    return int(left), int(top), int(right) + 1, int(bottom) + 1


def build_diamond_mask(width: int, height: int) -> np.ndarray:
    """Build a boolean mask for an isometric diamond (width = 2 * height)."""
    cx = width / 2.0
    cy = height / 2.0
    ys, xs = np.mgrid[0:height, 0:width]
    xs = xs + 0.5
    ys = ys + 0.5
    return (np.abs(xs - cx) / cx + np.abs(ys - cy) / cy) <= 1.0


def detect_layout(bbox: tuple[int, int, int, int], img_height: int) -> str:
    """Return 'bottom' if the content center is in the lower 40% of the image."""
    _, top, _, bottom = bbox
    cy = (top + bottom) / 2.0
    if cy >= img_height * 0.6:
        return "bottom"
    return "centered"


def _detect_box_base(alpha: np.ndarray):
    """Detect box base geometry from the alpha channel.

    Returns (top_row, widest_row, bottom_vertex, left_slope, right_slope,
    left_at_widest, right_at_widest) or None if no box base detected.
    """
    h, w = alpha.shape
    content_mask = alpha > 0
    has_content = np.any(content_mask, axis=1)
    if not has_content.any():
        return None

    content_rows = np.where(has_content)[0]
    top_row = int(content_rows[0])
    bot_row = int(content_rows[-1])
    content_height = bot_row - top_row + 1
    if content_height < 20:
        return None

    left_edges = np.argmax(content_mask, axis=1)
    right_edges = w - 1 - np.argmax(content_mask[:, ::-1], axis=1)
    widths = np.where(has_content, right_edges - left_edges + 1, 0)

    max_width = int(widths.max())
    widest_row = int(np.argmax(widths == max_width))

    half_height = widest_row - top_row
    if half_height < 10:
        return None

    bottom_vertex = widest_row + half_height - 1
    if bottom_vertex >= bot_row - content_height * 0.05:
        return None

    y_lo = top_row + int(half_height * 0.2)
    y_hi = top_row + int(half_height * 0.8)
    dy = y_hi - y_lo
    left_slope = (float(left_edges[y_hi]) - float(left_edges[y_lo])) / dy
    right_slope = (float(right_edges[y_hi]) - float(right_edges[y_lo])) / dy

    left_at_widest = float(left_edges[widest_row])
    right_at_widest = float(right_edges[widest_row])

    return (
        top_row, widest_row, bottom_vertex,
        left_slope, right_slope,
        left_at_widest, right_at_widest,
    )


def find_diamond_bottom_vertex(img: Image.Image) -> int | None:
    """Return the y-coordinate of the diamond bottom vertex, or None."""
    params = _detect_box_base(np.array(img)[:, :, 3])
    if params is None:
        return None
    return params[2]


def remove_box_base(img: Image.Image) -> tuple[Image.Image, bool]:
    """Erase the box sides and base, keeping only the diamond top face.

    Uses the edge slope from the expanding phase to project the diamond's
    converging edges below the widest row, then erases everything outside
    those projected edges and below the bottom vertex.
    """
    data = np.array(img)
    params = _detect_box_base(data[:, :, 3])
    if params is None:
        return img, False

    (top_row, widest_row, bottom_vertex,
     left_slope, right_slope,
     left_at_widest, right_at_widest) = params

    h, w = data.shape[:2]

    for y in range(widest_row, min(bottom_vertex + 1, h)):
        dy = y - widest_row
        dl = int(left_at_widest - left_slope * dy)
        dr = int(right_at_widest - right_slope * dy)
        if dl > 0:
            data[y, :dl, 3] = 0
        if dr + 1 < w:
            data[y, dr + 1 :, 3] = 0

    if bottom_vertex + 1 < h:
        data[bottom_vertex + 1 :, :, 3] = 0

    return Image.fromarray(data), True


def crop_to_diamond(
    img: Image.Image,
    target_size: tuple[int, int] | None,
    label: str = "",
    log_fn=None,
) -> Image.Image:
    """Detect the diamond content, mask it, and resize to target dimensions."""
    img, had_box = remove_box_base(img)

    bbox = find_content_bbox(img)
    if bbox is None:
        raise ValueError("Image is fully transparent -- nothing to crop")

    layout = detect_layout(bbox, img.height)
    if log_fn:
        box_info = ", box_base=removed" if had_box else ""
        log_fn(f"{label}: layout={layout}{box_info}")

    left, top, right, bottom = bbox
    content_w = right - left
    content_h = bottom - top

    diamond_w = content_w
    diamond_h = content_h

    cx_content = (left + right) / 2.0
    cy_content = (top + bottom) / 2.0

    crop_left = int(cx_content - diamond_w / 2)
    crop_top = int(cy_content - diamond_h / 2)
    crop_right = crop_left + diamond_w
    crop_bottom = crop_top + diamond_h

    canvas = Image.new("RGBA", (diamond_w, diamond_h), (0, 0, 0, 0))

    paste_sx = max(0, -crop_left)
    paste_sy = max(0, -crop_top)
    src_left = max(0, crop_left)
    src_top = max(0, crop_top)
    src_right = min(img.width, crop_right)
    src_bottom = min(img.height, crop_bottom)

    region = img.crop((src_left, src_top, src_right, src_bottom))
    canvas.paste(region, (paste_sx, paste_sy))

    mask = build_diamond_mask(diamond_w, diamond_h)
    data = np.array(canvas)
    data[~mask, 3] = 0
    canvas = Image.fromarray(data)

    if target_size:
        canvas = canvas.resize(target_size, Image.LANCZOS)
        final_mask = build_diamond_mask(target_size[0], target_size[1])
        data = np.array(canvas)
        data[~final_mask, 3] = 0
        canvas = Image.fromarray(data)

    return canvas


def process_file(
    src: Path, dst: Path, tolerance: int, target_size: tuple[int, int] | None
) -> None:
    img = Image.open(src)
    img = detect_and_remove_background(img, tolerance)
    result = crop_to_diamond(img, target_size, label=src.name, log_fn=tqdm.write)
    result.save(dst, "PNG")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch-crop PNG isometric tiles to diamond shape."
    )
    parser.add_argument("input", type=Path, help="Input folder containing PNG files")
    parser.add_argument("output", type=Path, help="Output folder for cropped PNGs")
    parser.add_argument(
        "--size",
        type=int,
        default=None,
        help="Target tile width in pixels (height = width/2). E.g. --size 256 → 256×128",
    )
    parser.add_argument(
        "--tolerance",
        type=int,
        default=10,
        help="Color distance tolerance for background removal (default: 10)",
    )
    args = parser.parse_args()

    if not args.input.is_dir():
        print(f"Error: input folder does not exist: {args.input}", file=sys.stderr)
        sys.exit(1)

    args.output.mkdir(parents=True, exist_ok=True)

    target_size = None
    if args.size:
        target_size = (args.size, args.size // 2)

    pngs = sorted(args.input.glob("*.png"))
    if not pngs:
        print("No PNG files found in input folder.")
        sys.exit(0)

    processed = 0
    skipped = 0
    failed = 0

    for path in tqdm(pngs, desc="Processing", unit="img"):
        dst = args.output / path.name
        try:
            process_file(path, dst, args.tolerance, target_size)
            processed += 1
        except Exception as e:
            tqdm.write(f"FAILED {path.name}: {e}")
            failed += 1

    total = processed + skipped + failed
    print(f"\nDone. {processed}/{total} processed, {failed} failed, {skipped} skipped.")


if __name__ == "__main__":
    main()
