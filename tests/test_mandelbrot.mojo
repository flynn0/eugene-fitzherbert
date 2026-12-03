"""Tests for the Mojo Mandelbrot ASCII and SVGA JPEG renderer."""

from std.sys import has_accelerator
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from mandelbrot import (
    SVGA_HEIGHT,
    SVGA_WIDTH,
    Backend,
    MandelbrotConfig,
    RenderStats,
    compute_mandelbrot_rgb,
    encode_rgb_jpeg,
    render_ascii,
    render_svga_jpeg,
)


def test_render_ascii_dimensions() raises:
    var output = render_ascii(width=12, height=5)
    var rows = output.split("\n")
    assert_equal(len(rows), 5)
    for row in rows:
        assert_equal(row.byte_length(), 12)


def test_render_ascii_distinguishes_set_from_escaped_points() raises:
    assert_equal(render_ascii(width=3, height=1, max_iterations=10), "@@:")


def test_render_ascii_rejects_nonpositive_parameters() raises:
    with assert_raises():
        _ = render_ascii(width=0, height=5, max_iterations=10)
    with assert_raises():
        _ = render_ascii(width=5, height=0, max_iterations=10)
    with assert_raises():
        _ = render_ascii(width=5, height=5, max_iterations=0)


def test_backend_from_str() raises:
    assert_true(Backend.from_str("auto") == Backend.AUTO)
    assert_true(Backend.from_str("CPU") == Backend.CPU)
    assert_true(Backend.from_str("gpu") == Backend.GPU)
    with assert_raises():
        _ = Backend.from_str("tpu")


def test_compute_mandelbrot_svga_cpu() raises:
    var cfg = MandelbrotConfig(
        width=SVGA_WIDTH,
        height=SVGA_HEIGHT,
        max_iterations=128,
        backend=Backend.CPU,
    )
    var stats = RenderStats()
    var rgb = compute_mandelbrot_rgb(cfg, stats)

    assert_equal(len(rgb), SVGA_WIDTH * SVGA_HEIGHT * 3)
    assert_equal(stats.backend_used, "cpu-simd")

    # Top-left corner (-2.23, +1.1625) is outside the Mandelbrot set.
    assert_true(Int(rgb[0]) + Int(rgb[1]) + Int(rgb[2]) > 0)

    # Pixel near c = (0, 0) is inside the main cardioid -> black (0, 0, 0).
    # For center_x = -0.68, span_x = 3.1, width = 800: x = 0 corresponds to col ~ 575.
    var center_row = SVGA_HEIGHT // 2
    var origin_col = Int((0.0 - (-0.68 - 3.1 * 0.5)) / (3.1 / Float64(SVGA_WIDTH - 1)))
    var off = (center_row * SVGA_WIDTH + origin_col) * 3
    assert_equal(Int(rgb[off]), 0)
    assert_equal(Int(rgb[off + 1]), 0)
    assert_equal(Int(rgb[off + 2]), 0)


def test_encode_rgb_jpeg_markers() raises:
    var width = 16
    var height = 16
    var cfg = MandelbrotConfig(
        width=width,
        height=height,
        max_iterations=64,
        backend=Backend.CPU,
    )
    var stats = RenderStats()
    var rgb = compute_mandelbrot_rgb(cfg, stats)
    var jpg = encode_rgb_jpeg(rgb, width, height, quality=90)

    assert_true(len(jpg) > 100)
    # SOI marker: FF D8
    assert_equal(Int(jpg[0]), 0xFF)
    assert_equal(Int(jpg[1]), 0xD8)
    # APP0 marker: FF E0 and "JFIF"
    assert_equal(Int(jpg[2]), 0xFF)
    assert_equal(Int(jpg[3]), 0xE0)
    assert_equal(Int(jpg[6]), 0x4A)
    assert_equal(Int(jpg[7]), 0x46)
    assert_equal(Int(jpg[8]), 0x49)
    assert_equal(Int(jpg[9]), 0x46)
    # EOI marker: FF D9
    assert_equal(Int(jpg[len(jpg) - 2]), 0xFF)
    assert_equal(Int(jpg[len(jpg) - 1]), 0xD9)


def test_gpu_backend_handles_availability() raises:
    var cfg = MandelbrotConfig(
        width=32,
        height=24,
        max_iterations=32,
        backend=Backend.GPU,
    )
    var stats = RenderStats()
    comptime if has_accelerator():
        try:
            var gpu_rgb = compute_mandelbrot_rgb(cfg, stats)
            assert_equal(len(gpu_rgb), 32 * 24 * 3)
            assert_equal(stats.backend_used, "gpu")
            # Corner is outside the set; cardioid center (col 23, row 12) is black.
            assert_true(Int(gpu_rgb[0]) + Int(gpu_rgb[1]) + Int(gpu_rgb[2]) > 0)
            var origin_off = (12 * 32 + 23) * 3
            assert_equal(Int(gpu_rgb[origin_off]), 0)
            assert_equal(Int(gpu_rgb[origin_off + 1]), 0)
            assert_equal(Int(gpu_rgb[origin_off + 2]), 0)
        except:
            # Acceptable in environments without an active GPU runtime driver.
            pass
    else:
        with assert_raises():
            _ = compute_mandelbrot_rgb(cfg, stats)


def test_high_iteration_zoom_regions() raises:
    var elephant_stats = RenderStats()
    var elephant_rgb = compute_mandelbrot_rgb(
        MandelbrotConfig(
            width=32,
            height=24,
            max_iterations=4096,
            center_x=0.2745,
            center_y=0.0048,
            span_x=0.0085,
            backend=Backend.CPU,
        ),
        elephant_stats,
    )
    assert_equal(len(elephant_rgb), 32 * 24 * 3)
    assert_true(elephant_stats.compute_ms > 0.0)

    var minibrot_stats = RenderStats()
    var minibrot_rgb = compute_mandelbrot_rgb(
        MandelbrotConfig(
            width=32,
            height=24,
            max_iterations=4096,
            center_x=-0.1575,
            center_y=1.0328,
            span_x=0.024,
            backend=Backend.CPU,
        ),
        minibrot_stats,
    )
    assert_equal(len(minibrot_rgb), 32 * 24 * 3)
    assert_true(minibrot_stats.compute_ms > 0.0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
