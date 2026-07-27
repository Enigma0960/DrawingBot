#!/usr/bin/env python3
"""
png_to_plotter_gcode.py

Convert a raster PNG into vector strokes (SVG) and FluidNC-compatible G-code.

Modes:
  outline    Trace contours around dark regions. Best for logos and silhouettes.
  centerline Skeletonize dark lines and trace their center paths. Best for line art.

Dependencies:
  pip install numpy opencv-python scikit-image
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
from xml.sax.saxutils import escape

import cv2
import numpy as np
from skimage.morphology import skeletonize

Point = tuple[float, float]
Stroke = list[Point]


@dataclass(frozen=True)
class PlotSettings:
    x_offset_mm: float
    y_offset_mm: float
    pen_up_mm: float
    pen_down_mm: float
    draw_feed_mm_min: float
    travel_feed_mm_min: float
    z_feed_mm_min: float
    pen_delay_s: float
    precision: int
    park_x_mm: float | None
    park_y_mm: float | None
    rapid_travel: bool


def euclidean(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def polyline_length(points: Sequence[Point]) -> float:
    return sum(euclidean(a, b) for a, b in zip(points, points[1:]))


def point_line_distance(point: Point, start: Point, end: Point) -> float:
    if start == end:
        return euclidean(point, start)
    x, y = point
    x1, y1 = start
    x2, y2 = end
    dx = x2 - x1
    dy = y2 - y1
    t = ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    projection = (x1 + t * dx, y1 + t * dy)
    return euclidean(point, projection)


def rdp(points: Sequence[Point], epsilon: float) -> Stroke:
    """Ramer-Douglas-Peucker simplification."""
    if len(points) <= 2 or epsilon <= 0:
        return list(points)

    start, end = points[0], points[-1]
    max_distance = -1.0
    split_index = 0
    for index in range(1, len(points) - 1):
        distance = point_line_distance(points[index], start, end)
        if distance > max_distance:
            max_distance = distance
            split_index = index

    if max_distance > epsilon:
        left = rdp(points[: split_index + 1], epsilon)
        right = rdp(points[split_index:], epsilon)
        return left[:-1] + right

    return [start, end]


def load_foreground_mask(
    input_path: Path,
    threshold: int | None,
    invert: bool,
    blur: int,
    close_kernel: int,
    open_kernel: int,
) -> np.ndarray:
    gray = cv2.imread(str(input_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Cannot read image: {input_path}")

    if blur > 0:
        kernel = blur if blur % 2 == 1 else blur + 1
        gray = cv2.GaussianBlur(gray, (kernel, kernel), 0)

    threshold_mode = cv2.THRESH_BINARY_INV if not invert else cv2.THRESH_BINARY
    if threshold is None:
        _, mask = cv2.threshold(gray, 0, 255, threshold_mode | cv2.THRESH_OTSU)
    else:
        if not 0 <= threshold <= 255:
            raise ValueError("--threshold must be in the range 0..255")
        _, mask = cv2.threshold(gray, threshold, 255, threshold_mode)

    if close_kernel > 0:
        kernel = np.ones((close_kernel, close_kernel), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if open_kernel > 0:
        kernel = np.ones((open_kernel, open_kernel), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return mask > 0


def crop_mask_to_foreground(mask: np.ndarray, padding_px: int) -> np.ndarray:
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return mask

    height, width = mask.shape
    y0 = max(0, int(rows.min()) - padding_px)
    y1 = min(height, int(rows.max()) + padding_px + 1)
    x0 = max(0, int(cols.min()) - padding_px)
    x1 = min(width, int(cols.max()) + padding_px + 1)
    return mask[y0:y1, x0:x1]


def extract_outline_strokes(
    mask: np.ndarray,
    min_area_px: float,
    simplify_px: float,
) -> list[Stroke]:
    contours, _ = cv2.findContours(
        (mask.astype(np.uint8) * 255),
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE,
    )

    strokes: list[Stroke] = []
    for contour in contours:
        area = abs(cv2.contourArea(contour))
        if area < min_area_px:
            continue

        raw = [(float(p[0][0]), float(p[0][1])) for p in contour]
        if len(raw) < 2:
            continue

        # Close contours explicitly so the output SVG/G-code matches the bitmap boundary.
        if raw[0] != raw[-1]:
            raw.append(raw[0])

        simplified = rdp(raw, simplify_px)
        if len(simplified) >= 2:
            strokes.append(simplified)

    return strokes


_NEIGHBOR_OFFSETS = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)


def _pixel_neighbors(pixel: tuple[int, int], pixels: set[tuple[int, int]]) -> list[tuple[int, int]]:
    row, col = pixel
    return [
        (row + dr, col + dc)
        for dr, dc in _NEIGHBOR_OFFSETS
        if (row + dr, col + dc) in pixels
    ]


def _edge_key(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    return (a, b) if a <= b else (b, a)


def _walk_skeleton_edge(
    start: tuple[int, int],
    first: tuple[int, int],
    pixels: set[tuple[int, int]],
    degrees: dict[tuple[int, int], int],
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]],
) -> list[tuple[int, int]]:
    path = [start, first]
    previous = start
    current = first
    visited_edges.add(_edge_key(start, first))

    while degrees[current] == 2:
        candidates = [p for p in _pixel_neighbors(current, pixels) if p != previous]
        if not candidates:
            break
        nxt = candidates[0]
        edge = _edge_key(current, nxt)
        if edge in visited_edges:
            break
        path.append(nxt)
        visited_edges.add(edge)
        previous, current = current, nxt

    return path


def extract_centerline_strokes(
    mask: np.ndarray,
    min_length_px: float,
    simplify_px: float,
) -> list[Stroke]:
    skeleton = skeletonize(mask)
    pixels: set[tuple[int, int]] = set(map(tuple, np.argwhere(skeleton)))
    if not pixels:
        return []

    degrees = {pixel: len(_pixel_neighbors(pixel, pixels)) for pixel in pixels}
    nodes = sorted(pixel for pixel, degree in degrees.items() if degree != 2)
    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    pixel_paths: list[list[tuple[int, int]]] = []

    # Trace branches and open paths from endpoints/junctions.
    for node in nodes:
        for neighbor in _pixel_neighbors(node, pixels):
            edge = _edge_key(node, neighbor)
            if edge not in visited_edges:
                pixel_paths.append(
                    _walk_skeleton_edge(node, neighbor, pixels, degrees, visited_edges)
                )

    # Trace any remaining degree-2 loops.
    for start in sorted(pixels):
        for first in _pixel_neighbors(start, pixels):
            edge = _edge_key(start, first)
            if edge in visited_edges:
                continue

            path = [start, first]
            previous = start
            current = first
            visited_edges.add(edge)

            while True:
                candidates = [
                    p
                    for p in _pixel_neighbors(current, pixels)
                    if p != previous and _edge_key(current, p) not in visited_edges
                ]
                if not candidates:
                    break
                nxt = candidates[0]
                path.append(nxt)
                visited_edges.add(_edge_key(current, nxt))
                previous, current = current, nxt
                if current == start:
                    break

            pixel_paths.append(path)

    strokes: list[Stroke] = []
    for path in pixel_paths:
        # Convert (row, col) into image (x, y).
        raw = [(float(col), float(row)) for row, col in path]
        if len(raw) < 2 or polyline_length(raw) < min_length_px:
            continue
        simplified = rdp(raw, simplify_px)
        if len(simplified) >= 2:
            strokes.append(simplified)

    return strokes


def remove_duplicate_points(stroke: Stroke, tolerance: float = 1e-12) -> Stroke:
    if not stroke:
        return []
    result = [stroke[0]]
    for point in stroke[1:]:
        if euclidean(point, result[-1]) > tolerance:
            result.append(point)
    return result


def transform_strokes(
    strokes: Sequence[Stroke],
    image_width_px: int,
    image_height_px: int,
    width_mm: float | None,
    height_mm: float | None,
    scale_mm_per_px: float | None,
    x_offset_mm: float,
    y_offset_mm: float,
    flip_y: bool,
    simplify_mm: float,
    min_stroke_mm: float,
) -> tuple[list[Stroke], float, float]:
    if width_mm is not None and width_mm <= 0:
        raise ValueError("--width-mm must be greater than zero")
    if height_mm is not None and height_mm <= 0:
        raise ValueError("--height-mm must be greater than zero")
    if scale_mm_per_px is not None and scale_mm_per_px <= 0:
        raise ValueError("--scale-mm-per-px must be greater than zero")

    if width_mm is not None or height_mm is not None:
        scales = []
        if width_mm is not None:
            scales.append(width_mm / image_width_px)
        if height_mm is not None:
            scales.append(height_mm / image_height_px)
        scale = min(scales)
    elif scale_mm_per_px is not None:
        scale = scale_mm_per_px
    else:
        scale = 0.2

    transformed: list[Stroke] = []
    for stroke in strokes:
        points: Stroke = []
        for x_px, y_px in stroke:
            x_mm = x_offset_mm + x_px * scale
            if flip_y:
                y_mm = y_offset_mm + (image_height_px - 1 - y_px) * scale
            else:
                y_mm = y_offset_mm + y_px * scale
            points.append((x_mm, y_mm))

        points = remove_duplicate_points(points)
        if simplify_mm > 0 and len(points) > 2:
            points = rdp(points, simplify_mm)
        if len(points) >= 2 and polyline_length(points) >= min_stroke_mm:
            transformed.append(points)

    plot_width_mm = (image_width_px - 1) * scale
    plot_height_mm = (image_height_px - 1) * scale
    return transformed, plot_width_mm, plot_height_mm


def order_strokes_nearest(strokes: Sequence[Stroke], start: Point = (0.0, 0.0)) -> list[Stroke]:
    """Greedy nearest-endpoint ordering, reversing strokes when useful."""
    remaining = [list(stroke) for stroke in strokes if len(stroke) >= 2]
    ordered: list[Stroke] = []
    current = start

    while remaining:
        best_index = 0
        best_reverse = False
        best_distance = float("inf")

        for index, stroke in enumerate(remaining):
            start_distance = euclidean(current, stroke[0])
            end_distance = euclidean(current, stroke[-1])
            if start_distance < best_distance:
                best_distance = start_distance
                best_index = index
                best_reverse = False
            if end_distance < best_distance:
                best_distance = end_distance
                best_index = index
                best_reverse = True

        stroke = remaining.pop(best_index)
        if best_reverse:
            stroke.reverse()
        ordered.append(stroke)
        current = stroke[-1]

    return ordered


def validate_bounds(
    strokes: Sequence[Stroke],
    bed_width_mm: float | None,
    bed_height_mm: float | None,
) -> None:
    if not strokes:
        return
    xs = [x for stroke in strokes for x, _ in stroke]
    ys = [y for stroke in strokes for _, y in stroke]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    if min_x < 0 or min_y < 0:
        raise ValueError(
            f"Plot exceeds negative coordinates: X={min_x:.3f}..{max_x:.3f}, "
            f"Y={min_y:.3f}..{max_y:.3f}"
        )
    if bed_width_mm is not None and max_x > bed_width_mm:
        raise ValueError(
            f"Plot X maximum {max_x:.3f} mm exceeds --bed-width-mm {bed_width_mm:.3f} mm"
        )
    if bed_height_mm is not None and max_y > bed_height_mm:
        raise ValueError(
            f"Plot Y maximum {max_y:.3f} mm exceeds --bed-height-mm {bed_height_mm:.3f} mm"
        )


def write_svg(
    output_path: Path,
    strokes: Sequence[Stroke],
    plot_width_mm: float,
    plot_height_mm: float,
    x_offset_mm: float,
    y_offset_mm: float,
    stroke_width_mm: float,
) -> None:
    total_width = max(plot_width_mm + x_offset_mm, 1.0)
    total_height = max(plot_height_mm + y_offset_mm, 1.0)

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'width="{total_width:.3f}mm" height="{total_height:.3f}mm" '
            f'viewBox="0 0 {total_width:.3f} {total_height:.3f}">'
        ),
        '<g fill="none" stroke="black" stroke-linecap="round" stroke-linejoin="round">',
    ]

    for stroke in strokes:
        points = " ".join(f"{x:.4f},{total_height - y:.4f}" for x, y in stroke)
        lines.append(
            f'<polyline points="{escape(points)}" stroke-width="{stroke_width_mm:.4f}" />'
        )

    lines.extend(["</g>", "</svg>", ""])
    output_path.write_text("\n".join(lines), encoding="utf-8")


def format_number(value: float, precision: int) -> str:
    if precision <= 0:
        return str(int(round(value)))
    text = f"{value:.{precision}f}".rstrip("0").rstrip(".")
    return text if text not in {"", "-0"} else "0"


def append_pen_move(
    lines: list[str],
    z_mm: float,
    z_feed_mm_min: float,
    delay_s: float,
    precision: int,
) -> None:
    # Use controlled G1 motion so the configured Z feed is honored.
    lines.append(
        f"G1 Z{format_number(z_mm, precision)} F{format_number(z_feed_mm_min, 0)}"
    )
    if delay_s > 0:
        lines.append(f"G4 P{format_number(delay_s, 3)}")


def write_gcode(
    output_path: Path,
    strokes: Sequence[Stroke],
    settings: PlotSettings,
    source_name: str,
) -> None:
    lines = [
        f"; Generated from {source_name}",
        f"; Strokes: {len(strokes)}",
        "; FluidNC pen plotter: Z is an rc_servo virtual axis",
        "G21 ; millimetres",
        "G90 ; absolute positioning",
        "G94 ; feed rate per minute",
    ]

    append_pen_move(
        lines,
        settings.pen_up_mm,
        settings.z_feed_mm_min,
        settings.pen_delay_s,
        settings.precision,
    )

    for index, stroke in enumerate(strokes, start=1):
        start_x, start_y = stroke[0]
        lines.append(f"; Stroke {index}")
        travel_code = "G0" if settings.rapid_travel else "G1"
        travel_feed = (
            ""
            if settings.rapid_travel
            else f" F{format_number(settings.travel_feed_mm_min, 0)}"
        )
        lines.append(
            f"{travel_code} "
            f"X{format_number(start_x, settings.precision)} "
            f"Y{format_number(start_y, settings.precision)}"
            f"{travel_feed}"
        )
        append_pen_move(
            lines,
            settings.pen_down_mm,
            settings.z_feed_mm_min,
            settings.pen_delay_s,
            settings.precision,
        )

        first_motion = True
        for x, y in stroke[1:]:
            feed = (
                f" F{format_number(settings.draw_feed_mm_min, 0)}"
                if first_motion
                else ""
            )
            lines.append(
                "G1 "
                f"X{format_number(x, settings.precision)} "
                f"Y{format_number(y, settings.precision)}"
                f"{feed}"
            )
            first_motion = False

        append_pen_move(
            lines,
            settings.pen_up_mm,
            settings.z_feed_mm_min,
            settings.pen_delay_s,
            settings.precision,
        )

    if settings.park_x_mm is not None or settings.park_y_mm is not None:
        parts = ["G0" if settings.rapid_travel else "G1"]
        if settings.park_x_mm is not None:
            parts.append(f"X{format_number(settings.park_x_mm, settings.precision)}")
        if settings.park_y_mm is not None:
            parts.append(f"Y{format_number(settings.park_y_mm, settings.precision)}")
        if not settings.rapid_travel:
            parts.append(f"F{format_number(settings.travel_feed_mm_min, 0)}")
        lines.append(" ".join(parts))

    lines.extend(["M2", ""])
    output_path.write_text("\n".join(lines), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert PNG line art to SVG vector strokes and FluidNC G-code."
    )
    parser.add_argument("input", type=Path, help="Input PNG image")
    parser.add_argument("--svg", type=Path, help="Output SVG path")
    parser.add_argument("--gcode", type=Path, help="Output G-code path")
    parser.add_argument(
        "--mode",
        choices=("centerline", "outline"),
        default="centerline",
        help="Vectorisation mode (default: centerline)",
    )

    raster = parser.add_argument_group("raster preprocessing")
    raster.add_argument(
        "--threshold",
        type=int,
        default=None,
        help="0..255 threshold; default uses Otsu automatic threshold",
    )
    raster.add_argument(
        "--invert",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Treat light pixels as foreground instead of dark pixels",
    )
    raster.add_argument("--blur", type=int, default=0, help="Gaussian blur kernel size")
    raster.add_argument(
        "--close-kernel",
        type=int,
        default=0,
        help="Morphological close kernel size; joins small gaps",
    )
    raster.add_argument(
        "--open-kernel",
        type=int,
        default=0,
        help="Morphological open kernel size; removes isolated noise",
    )
    raster.add_argument(
        "--crop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Crop empty bitmap margins before scaling (default: enabled)",
    )
    raster.add_argument(
        "--crop-padding-px",
        type=int,
        default=2,
        help="Foreground crop padding in pixels",
    )
    raster.add_argument(
        "--min-area-px",
        type=float,
        default=8.0,
        help="Minimum contour area for outline mode",
    )
    raster.add_argument(
        "--min-length-px",
        type=float,
        default=5.0,
        help="Minimum skeleton path length for centerline mode",
    )
    raster.add_argument(
        "--simplify-px",
        type=float,
        default=0.8,
        help="Polyline simplification before scaling, in pixels",
    )

    geometry = parser.add_argument_group("plot geometry")
    geometry.add_argument("--width-mm", type=float, help="Maximum drawing width")
    geometry.add_argument("--height-mm", type=float, help="Maximum drawing height")
    geometry.add_argument(
        "--scale-mm-per-px",
        type=float,
        help="Scale used only when width/height are omitted",
    )
    geometry.add_argument("--x-offset-mm", type=float, default=10.0)
    geometry.add_argument("--y-offset-mm", type=float, default=10.0)
    geometry.add_argument(
        "--flip-y",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Convert image Y-down into machine Y-up (default: enabled)",
    )
    geometry.add_argument(
        "--simplify-mm",
        type=float,
        default=0.15,
        help="Final path simplification tolerance in mm",
    )
    geometry.add_argument(
        "--min-stroke-mm",
        type=float,
        default=0.5,
        help="Discard shorter vector strokes",
    )
    geometry.add_argument("--bed-width-mm", type=float)
    geometry.add_argument("--bed-height-mm", type=float)
    geometry.add_argument(
        "--optimize-order",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Greedy nearest-endpoint stroke ordering",
    )

    machine = parser.add_argument_group("G-code and pen control")
    machine.add_argument("--pen-up-mm", type=float, default=0.0)
    machine.add_argument("--pen-down-mm", type=float, default=-5.0)
    machine.add_argument("--draw-feed", type=float, default=1800.0)
    machine.add_argument("--travel-feed", type=float, default=4000.0)
    machine.add_argument("--z-feed", type=float, default=500.0)
    machine.add_argument("--pen-delay", type=float, default=0.15)
    machine.add_argument("--precision", type=int, default=3)
    machine.add_argument("--park-x-mm", type=float)
    machine.add_argument("--park-y-mm", type=float)
    machine.add_argument("--svg-stroke-width-mm", type=float, default=0.2)
    machine.add_argument(
        "--rapid-travel",
        action="store_true",
        help=(
            "Use G0 for pen-up XY travel. By default G1 is used so "
            "--travel-feed is honored and first runs remain conservative."
        ),
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    input_path: Path = args.input
    if not input_path.is_file():
        parser.error(f"Input file does not exist: {input_path}")

    svg_path = args.svg or input_path.with_suffix(".svg")
    gcode_path = args.gcode or input_path.with_suffix(".gcode")

    try:
        mask = load_foreground_mask(
            input_path=input_path,
            threshold=args.threshold,
            invert=args.invert,
            blur=args.blur,
            close_kernel=args.close_kernel,
            open_kernel=args.open_kernel,
        )
        if args.crop:
            mask = crop_mask_to_foreground(mask, max(0, args.crop_padding_px))

        if args.mode == "outline":
            pixel_strokes = extract_outline_strokes(
                mask=mask,
                min_area_px=args.min_area_px,
                simplify_px=args.simplify_px,
            )
        else:
            pixel_strokes = extract_centerline_strokes(
                mask=mask,
                min_length_px=args.min_length_px,
                simplify_px=args.simplify_px,
            )

        image_height_px, image_width_px = mask.shape
        strokes, plot_width_mm, plot_height_mm = transform_strokes(
            strokes=pixel_strokes,
            image_width_px=image_width_px,
            image_height_px=image_height_px,
            width_mm=args.width_mm,
            height_mm=args.height_mm,
            scale_mm_per_px=args.scale_mm_per_px,
            x_offset_mm=args.x_offset_mm,
            y_offset_mm=args.y_offset_mm,
            flip_y=args.flip_y,
            simplify_mm=args.simplify_mm,
            min_stroke_mm=args.min_stroke_mm,
        )

        if not strokes:
            raise ValueError(
                "No drawable strokes were produced. Try changing --threshold, "
                "--invert, --mode, or noise filters."
            )

        if args.optimize_order:
            strokes = order_strokes_nearest(
                strokes,
                start=(args.x_offset_mm, args.y_offset_mm),
            )

        validate_bounds(strokes, args.bed_width_mm, args.bed_height_mm)

        svg_path.parent.mkdir(parents=True, exist_ok=True)
        gcode_path.parent.mkdir(parents=True, exist_ok=True)

        write_svg(
            output_path=svg_path,
            strokes=strokes,
            plot_width_mm=plot_width_mm,
            plot_height_mm=plot_height_mm,
            x_offset_mm=args.x_offset_mm,
            y_offset_mm=args.y_offset_mm,
            stroke_width_mm=args.svg_stroke_width_mm,
        )
        write_gcode(
            output_path=gcode_path,
            strokes=strokes,
            settings=PlotSettings(
                x_offset_mm=args.x_offset_mm,
                y_offset_mm=args.y_offset_mm,
                pen_up_mm=args.pen_up_mm,
                pen_down_mm=args.pen_down_mm,
                draw_feed_mm_min=args.draw_feed,
                travel_feed_mm_min=args.travel_feed,
                z_feed_mm_min=args.z_feed,
                pen_delay_s=args.pen_delay,
                precision=args.precision,
                park_x_mm=args.park_x_mm,
                park_y_mm=args.park_y_mm,
                rapid_travel=args.rapid_travel,
            ),
            source_name=input_path.name,
        )

        total_draw_mm = sum(polyline_length(stroke) for stroke in strokes)
        print(f"Input: {input_path}")
        print(f"Mode: {args.mode}")
        print(f"Strokes: {len(strokes)}")
        print(f"Approximate drawing path: {total_draw_mm:.1f} mm")
        print(f"Drawing bounds: {plot_width_mm:.1f} x {plot_height_mm:.1f} mm")
        print(f"SVG: {svg_path}")
        print(f"G-code: {gcode_path}")
        return 0

    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
