#!/usr/bin/env python3
"""Generate test images and verify diamond_crop works correctly."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from diamond_crop import (
    build_diamond_mask,
    crop_to_diamond,
    detect_and_remove_background,
    detect_layout,
    find_content_bbox,
    find_diamond_bottom_vertex,
    remove_box_base,
)

TEST_DIR = Path("test_input")
OUT_DIR = Path("test_output")

CANVAS = 2048
DIAMOND_W = 800
DIAMOND_H = 400
FACE_COLOR = [100, 150, 80]
BOX_COLOR = [60, 70, 80]


# ── helpers to build test tiles ──────────────────────────────────────

def _place_diamond(canvas_w, canvas_h, dw, dh, cx, cy, bg_mode):
    if bg_mode == "white":
        img = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    else:
        img = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    data = np.array(img)
    mask = build_diamond_mask(dw, dh)
    x0 = cx - dw // 2
    y0 = cy - dh // 2
    region = data[y0 : y0 + dh, x0 : x0 + dw]
    color = FACE_COLOR if bg_mode == "white" else FACE_COLOR + [255]
    region[mask] = color
    return Image.fromarray(data)


def _place_box_tile(canvas_w, canvas_h, dw, dh, box_depth, cx, top_y, bg_mode):
    """Diamond face on top, box rectangle below diamond center."""
    if bg_mode == "white":
        img = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    else:
        img = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    data = np.array(img)
    dx = cx - dw // 2
    mid_y = top_y + dh // 2

    box_c = BOX_COLOR if bg_mode == "white" else BOX_COLOR + [255]
    data[mid_y : mid_y + box_depth, dx : dx + dw] = box_c

    mask = build_diamond_mask(dw, dh)
    face_c = FACE_COLOR if bg_mode == "white" else FACE_COLOR + [255]
    data[top_y : top_y + dh, dx : dx + dw][mask] = face_c
    return Image.fromarray(data)


# ── flat diamond constructors ────────────────────────────────────────

def make_centered_transparent():
    return _place_diamond(CANVAS, CANVAS, DIAMOND_W, DIAMOND_H,
                          CANVAS // 2, CANVAS // 2, "transparent")

def make_centered_white():
    return _place_diamond(CANVAS, CANVAS, DIAMOND_W, DIAMOND_H,
                          CANVAS // 2, CANVAS // 2, "white")

def make_bottom_transparent():
    return _place_diamond(CANVAS, CANVAS, DIAMOND_W, DIAMOND_H,
                          CANVAS // 2, CANVAS - DIAMOND_H // 2 - 50, "transparent")

def make_bottom_white():
    return _place_diamond(CANVAS, CANVAS, DIAMOND_W, DIAMOND_H,
                          CANVAS // 2, CANVAS - DIAMOND_H // 2 - 50, "white")


# ── box-base tile constructors ───────────────────────────────────────

BOX_DEPTH = 400

def make_box_centered_transparent():
    top_y = (CANVAS - DIAMOND_H - BOX_DEPTH) // 2
    return _place_box_tile(CANVAS, CANVAS, DIAMOND_W, DIAMOND_H,
                           BOX_DEPTH, CANVAS // 2, top_y, "transparent")

def make_box_centered_white():
    top_y = (CANVAS - DIAMOND_H - BOX_DEPTH) // 2
    return _place_box_tile(CANVAS, CANVAS, DIAMOND_W, DIAMOND_H,
                           BOX_DEPTH, CANVAS // 2, top_y, "white")

def make_box_bottom_transparent():
    top_y = CANVAS - DIAMOND_H - BOX_DEPTH - 50
    return _place_box_tile(CANVAS, CANVAS, DIAMOND_W, DIAMOND_H,
                           BOX_DEPTH, CANVAS // 2, top_y, "transparent")

def make_box_bottom_white():
    top_y = CANVAS - DIAMOND_H - BOX_DEPTH - 50
    return _place_box_tile(CANVAS, CANVAS, DIAMOND_W, DIAMOND_H,
                           BOX_DEPTH, CANVAS // 2, top_y, "white")


# ── assertions ───────────────────────────────────────────────────────

def assert_no_content_outside_diamond(img, label):
    data = np.array(img)
    mask = build_diamond_mask(img.width, img.height)
    outside = data[~mask, 3]
    assert np.all(outside == 0), (
        f"{label}: {np.count_nonzero(outside)} opaque pixels outside diamond")


def assert_has_content_inside_diamond(img, label):
    data = np.array(img)
    mask = build_diamond_mask(img.width, img.height)
    inside = data[mask, 3]
    pct = np.count_nonzero(inside) / len(inside) * 100
    assert pct > 50, f"{label}: only {pct:.1f}% opaque inside diamond"


def assert_diamond_centered(img, label):
    bbox = find_content_bbox(img)
    assert bbox is not None, f"{label}: no content"
    left, top, right, bottom = bbox
    cx = (left + right) / 2.0
    cy = (top + bottom) / 2.0
    tol = 3
    assert abs(cx - img.width / 2.0) <= tol, (
        f"{label}: cx={cx:.1f}, expected ~{img.width/2.0}")
    assert abs(cy - img.height / 2.0) <= tol, (
        f"{label}: cy={cy:.1f}, expected ~{img.height/2.0}")


def assert_no_box_color(img, label):
    """Verify no opaque pixel has the box-side color."""
    data = np.array(img)
    opaque = data[:, :, 3] > 128
    rgb = data[:, :, :3].astype(int)
    is_box = np.all(np.abs(rgb - BOX_COLOR) <= 2, axis=2)
    count = int(np.sum(opaque & is_box))
    assert count == 0, f"{label}: {count} box-color pixels remain"


# ── tests ────────────────────────────────────────────────────────────

def test_layout_detection():
    print("  centered layout...", end=" ")
    img = make_centered_transparent()
    bbox = find_content_bbox(img.convert("RGBA"))
    assert detect_layout(bbox, img.height) == "centered"
    print("OK")

    print("  bottom layout...", end=" ")
    img = make_bottom_transparent()
    bbox = find_content_bbox(img.convert("RGBA"))
    assert detect_layout(bbox, img.height) == "bottom"
    print("OK")


def test_background_removal():
    print("  white RGB bg removed...", end=" ")
    img = make_centered_white()
    r = detect_and_remove_background(img, 10)
    assert np.array(r)[0, 0, 3] == 0
    print("OK")

    print("  transparent bg unchanged...", end=" ")
    img = make_centered_transparent()
    r = detect_and_remove_background(img, 10)
    assert np.array_equal(np.array(img), np.array(r))
    print("OK")


def test_box_base_detection():
    print("  flat diamond -> no box base...", end=" ")
    img = make_centered_transparent()
    bv = find_diamond_bottom_vertex(img)
    assert bv is None, f"expected None, got {bv}"
    print("OK")

    print("  box tile -> box base detected...", end=" ")
    img = make_box_centered_transparent()
    bv = find_diamond_bottom_vertex(img)
    assert bv is not None, "expected box base detection"
    print(f"OK (vertex={bv})")


def _run_crop(label, img, target_size=None):
    img = detect_and_remove_background(img, tolerance=10)
    logs = []
    result = crop_to_diamond(img, target_size, label=label, log_fn=logs.append)
    info = logs[0].split(": ", 1)[1] if logs else ""
    print(f"  {label} -> {result.width}x{result.height} ({info})")
    return result


def test_flat_diamond_crop():
    cases = [
        ("centered_transparent", make_centered_transparent()),
        ("centered_white", make_centered_white()),
        ("bottom_transparent", make_bottom_transparent()),
        ("bottom_white", make_bottom_white()),
    ]
    for label, img in cases:
        result = _run_crop(label, img)
        assert_no_content_outside_diamond(result, label)
        assert_has_content_inside_diamond(result, label)
        assert_diamond_centered(result, label)
    print("  all 4 flat scenarios OK")


def test_box_base_crop():
    cases = [
        ("box_centered_transparent", make_box_centered_transparent()),
        ("box_centered_white", make_box_centered_white()),
        ("box_bottom_transparent", make_box_bottom_transparent()),
        ("box_bottom_white", make_box_bottom_white()),
    ]
    for label, img in cases:
        result = _run_crop(label, img)
        assert_has_content_inside_diamond(result, label)
        assert_diamond_centered(result, label)
        assert_no_box_color(result, label)
    print("  all 4 box-base scenarios: base removed, diamond centered OK")


def test_resize():
    for label, img in [
        ("resize_flat", make_centered_transparent()),
        ("resize_box", make_box_centered_transparent()),
    ]:
        result = _run_crop(label, img, target_size=(256, 128))
        assert result.size == (256, 128), f"{label}: got {result.size}"
    print("  resize to 256x128 OK")


def test_cli_end_to_end():
    print("  generating 8 test PNGs...", end=" ")
    shutil.rmtree(TEST_DIR, ignore_errors=True)
    shutil.rmtree(OUT_DIR, ignore_errors=True)
    TEST_DIR.mkdir()

    make_centered_transparent().save(TEST_DIR / "flat_ct.png")
    make_centered_white().save(TEST_DIR / "flat_cw.png")
    make_bottom_transparent().save(TEST_DIR / "flat_bt.png")
    make_bottom_white().save(TEST_DIR / "flat_bw.png")
    make_box_centered_transparent().save(TEST_DIR / "box_ct.png")
    make_box_centered_white().save(TEST_DIR / "box_cw.png")
    make_box_bottom_transparent().save(TEST_DIR / "box_bt.png")
    make_box_bottom_white().save(TEST_DIR / "box_bw.png")
    (TEST_DIR / "notes.txt").write_text("not a png")
    print("done")

    print("  running CLI --size 256...", end=" ")
    result = subprocess.run(
        ["python", "diamond_crop.py",
         str(TEST_DIR), str(OUT_DIR),
         "--size", "256", "--tolerance", "10"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, f"CLI failed:\n{result.stderr}\n{result.stdout}"
    print("OK")

    outputs = sorted(OUT_DIR.glob("*.png"))
    assert len(outputs) == 8, f"expected 8 outputs, got {len(outputs)}"

    for p in outputs:
        img = Image.open(p)
        label = p.stem
        assert img.size == (256, 128), f"{label}: expected 256x128, got {img.size}"
        assert_has_content_inside_diamond(img, label)
        assert_diamond_centered(img, label)

        if label.startswith("box_"):
            assert_no_box_color(img, label)

    print(f"  {len(outputs)} outputs verified: 256x128, centered, box removed OK")

    shutil.rmtree(TEST_DIR)
    shutil.rmtree(OUT_DIR)


def main():
    print("Running tests...\n")

    print("[1/7] Layout detection")
    test_layout_detection()

    print("[2/7] Background removal")
    test_background_removal()

    print("[3/7] Box base detection")
    test_box_base_detection()

    print("[4/7] Flat diamond cropping")
    test_flat_diamond_crop()

    print("[5/7] Box-base diamond cropping")
    test_box_base_crop()

    print("[6/7] Resize")
    test_resize()

    print("[7/7] CLI end-to-end")
    test_cli_end_to_end()

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
