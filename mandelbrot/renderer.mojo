"""Mojo Mandelbrot renderer with ASCII output, CPU SIMD+multicore, and GPU acceleration."""

from std.math import cos, log2
from std.memory import Pointer
from std.sys import has_accelerator
from std.sys.info import simd_width_of
from std.time import perf_counter_ns
from max.algorithm import parallelize
from max.gpu import global_idx
from max.gpu.host import DeviceContext

from .jpeg import write_jpeg


comptime SVGA_WIDTH: Int = 800
comptime SVGA_HEIGHT: Int = 600
comptime _ASCII_SHADES: String = " .:-=+*#%@"
comptime _TWO_PI: Float32 = 6.283185307179586


@fieldwise_init
struct Backend(Equatable, ImplicitlyCopyable, Movable):
    """Compute backend selection for Mandelbrot rendering."""

    var value: Int

    comptime AUTO = Backend(0)
    comptime CPU = Backend(1)
    comptime GPU = Backend(2)

    def __eq__(self, other: Backend) -> Bool:
        return self.value == other.value

    def name(self) -> String:
        if self.value == 1:
            return "cpu"
        if self.value == 2:
            return "gpu"
        return "auto"

    @staticmethod
    def from_str(text: String) raises -> Backend:
        var lower = text.lower()
        if lower == "auto":
            return Backend.AUTO
        if lower == "cpu":
            return Backend.CPU
        if lower == "gpu":
            return Backend.GPU
        raise Error("invalid backend '" + text + "': expected auto, cpu, or gpu")


struct RenderStats(Copyable, Movable):
    """Timing and backend metadata from a render invocation."""

    var backend_used: String
    var device_name: String
    var compute_ms: Float64
    var encode_ms: Float64
    var total_ms: Float64
    var bytes_written: Int

    def __init__(out self):
        self.backend_used = ""
        self.device_name = ""
        self.compute_ms = 0.0
        self.encode_ms = 0.0
        self.total_ms = 0.0
        self.bytes_written = 0


struct MandelbrotConfig(Copyable, Movable):
    """Configuration for Mandelbrot ASCII or SVGA JPEG rendering."""

    var width: Int
    var height: Int
    var max_iterations: Int
    var center_x: Float64
    var center_y: Float64
    var span_x: Float64
    var quality: Int
    var backend: Backend

    def __init__(
        out self,
        width: Int = SVGA_WIDTH,
        height: Int = SVGA_HEIGHT,
        max_iterations: Int = 256,
        center_x: Float64 = -0.68,
        center_y: Float64 = 0.0,
        span_x: Float64 = 3.1,
        quality: Int = 92,
        backend: Backend = Backend.AUTO,
    ):
        self.width = width
        self.height = height
        self.max_iterations = max_iterations
        self.center_x = center_x
        self.center_y = center_y
        self.span_x = span_x
        self.quality = quality
        self.backend = backend


def _validate_dimensions(width: Int, height: Int, max_iterations: Int) raises:
    if width < 1 or height < 1:
        raise Error("width and height must be positive")
    if max_iterations < 1:
        raise Error("max_iterations must be positive")


def render_ascii(
    width: Int = 80,
    height: Int = 24,
    max_iterations: Int = 100,
) raises -> String:
    """Return an ASCII rendering of the Mandelbrot set."""
    _validate_dimensions(width, height, max_iterations)

    var x_min = -2.0
    var x_max = 1.0
    var y_span = (x_max - x_min) * Float64(height) * 2.0 / Float64(width)
    var y_min = -y_span / 2.0
    var y_max = y_span / 2.0
    var shade_count = _ASCII_SHADES.byte_length()
    var denom = max(max_iterations - 1, 1)

    var out = String()
    for row in range(height):
        var imaginary = (
            0.0
            if height == 1
            else y_max - Float64(row) * (y_max - y_min) / Float64(height - 1)
        )
        for column in range(width):
            var real = (
                (x_min + x_max) / 2.0
                if width == 1
                else x_min + Float64(column) * (x_max - x_min) / Float64(width - 1)
            )
            var zr = 0.0
            var zi = 0.0
            var escaped_iter = max_iterations - 1

            for iteration in range(max_iterations):
                var zr2 = zr * zr
                var zi2 = zi * zi
                var next_zr = zr2 - zi2 + real
                var next_zi = 2.0 * zr * zi + imaginary
                zr = next_zr
                zi = next_zi
                if zr * zr + zi * zi > 4.0:
                    escaped_iter = iteration
                    break

            var shade_idx = escaped_iter * (shade_count - 1) // denom
            out += _ASCII_SHADES[byte=shade_idx]
        if row + 1 < height:
            out += "\n"

    return out^


@always_inline
def _mandelbrot_color_simd[
    W: Int
](
    cr: SIMD[DType.float32, W],
    ci: SIMD[DType.float32, W],
    max_iterations: Int32,
) -> Tuple[SIMD[DType.uint8, W], SIMD[DType.uint8, W], SIMD[DType.uint8, W]]:
    """Compute smooth-colored RGB pixels for W points simultaneously (W=1 on GPU, W=SIMD on CPU)."""
    # Fast analytical rejection for the main cardioid and period-2 bulb.
    var cr_shifted = cr - Float32(0.25)
    var ci2 = ci * ci
    var q = cr_shifted * cr_shifted + ci2
    var in_cardioid = (q * (q + cr_shifted)).le(Float32(0.25) * ci2)
    var cr_plus1 = cr + Float32(1.0)
    var in_bulb = (cr_plus1 * cr_plus1 + ci2).le(Float32(0.0625))
    var inside_fast = in_cardioid | in_bulb

    var active = ~inside_fast
    var zr = SIMD[DType.float32, W](0.0)
    var zi = SIMD[DType.float32, W](0.0)
    var iters = SIMD[DType.float32, W](0.0)

    for _ in range(Int(max_iterations)):
        var zr2 = zr * zr
        var zi2 = zi * zi
        var escaped = (zr2 + zi2).gt(Float32(256.0))
        active = active & ~escaped
        if not any(active):
            break
        var next_zi = Float32(2.0) * zr * zi + ci
        var next_zr = zr2 - zi2 + cr
        zr = active.select(next_zr, zr)
        zi = active.select(next_zi, zi)
        iters = active.select(iters + Float32(1.0), iters)

    var in_set = inside_fast | active
    var mag2 = zr * zr + zi * zi
    var safe_mag2 = mag2.lt(Float32(4.0)).select(SIMD[DType.float32, W](4.0), mag2)
    var log_zn = log2(safe_mag2) * Float32(0.5)
    var safe_log_zn = log_zn.lt(Float32(1.0001)).select(
        SIMD[DType.float32, W](1.0001), log_zn
    )
    var smooth = iters + Float32(1.0) - log2(safe_log_zn)
    smooth = smooth.lt(Float32(0.0)).select(SIMD[DType.float32, W](0.0), smooth)

    # Smooth cyclic cosine palette: deep midnight -> electric cyan -> warm gold -> cobalt.
    var t = smooth * Float32(0.036)
    var r_f = Float32(0.5) + Float32(0.5) * cos(_TWO_PI * (t + Float32(0.56)))
    var g_f = Float32(0.5) + Float32(0.5) * cos(_TWO_PI * (t + Float32(0.68)))
    var b_f = Float32(0.5) + Float32(0.5) * cos(_TWO_PI * (t + Float32(0.84)))

    # Slight luminance boost for intricate high-iteration boundary filaments.
    var r_u8 = in_set.select(
        SIMD[DType.uint8, W](0),
        (r_f * Float32(255.0)).cast[DType.uint8](),
    )
    var g_u8 = in_set.select(
        SIMD[DType.uint8, W](0),
        (g_f * Float32(255.0)).cast[DType.uint8](),
    )
    var b_u8 = in_set.select(
        SIMD[DType.uint8, W](0),
        (b_f * Float32(255.0)).cast[DType.uint8](),
    )
    return (r_u8, g_u8, b_u8)


def _viewport_bounds(
    width: Int,
    height: Int,
    center_x: Float64,
    center_y: Float64,
    span_x: Float64,
) raises -> Tuple[Float32, Float32, Float32, Float32]:
    if span_x <= 0.0:
        raise Error("span_x must be positive")
    var x_min = center_x - span_x * 0.5
    var span_y = span_x * Float64(height) / Float64(width)
    var y_max = center_y + span_y * 0.5
    var x_step = span_x / Float64(max(width - 1, 1))
    var y_step = span_y / Float64(max(height - 1, 1))
    return (Float32(x_min), Float32(x_step), Float32(y_max), Float32(y_step))


def _mandelbrot_rgb_gpu_kernel(
    out_ptr: Pointer[UInt8, MutAnyOrigin],
    width: Int32,
    height: Int32,
    max_iterations: Int32,
    x_min: Float32,
    x_step: Float32,
    y_max: Float32,
    y_step: Float32,
):
    var px = Int32(global_idx.x)
    var py = Int32(global_idx.y)
    if px >= width or py >= height:
        return

    var cr = SIMD[DType.float32, 1](x_min + Float32(px) * x_step)
    var ci = SIMD[DType.float32, 1](y_max - Float32(py) * y_step)
    var r, g, b = _mandelbrot_color_simd[1](cr, ci, max_iterations)

    var base = Int(py * width + px) * 3
    out_ptr[unsafe_offset=base] = r[0]
    out_ptr[unsafe_offset=base + 1] = g[0]
    out_ptr[unsafe_offset=base + 2] = b[0]


def _compute_mandelbrot_cpu(
    width: Int,
    height: Int,
    max_iterations: Int,
    x_min: Float32,
    x_step: Float32,
    y_max: Float32,
    y_step: Float32,
) -> List[UInt8]:
    var total_bytes = width * height * 3
    var rgb = List[UInt8](capacity=total_bytes)
    rgb.resize(total_bytes, UInt8(0))
    var out_ptr = rgb.unsafe_ptr()

    comptime W = simd_width_of[DType.float32]()
    var lane_offsets = SIMD[DType.float32, W]()
    for lane in range(W):
        lane_offsets[lane] = Float32(lane)

    var max_iter_i32 = Int32(max_iterations)

    def render_row(row: Int) {
        imm width,
        imm x_min,
        imm x_step,
        imm y_max,
        imm y_step,
        imm lane_offsets,
        imm max_iter_i32,
        imm out_ptr,
    }:
        var ci_val = y_max - Float32(row) * y_step
        var ci_vec = SIMD[DType.float32, W](ci_val)
        var row_base = row * width * 3

        var col = 0
        while col + W <= width:
            var px_vec = SIMD[DType.float32, W](Float32(col)) + lane_offsets
            var cr_vec = SIMD[DType.float32, W](x_min) + px_vec * x_step
            var r_vec, g_vec, b_vec = _mandelbrot_color_simd[W](
                cr_vec, ci_vec, max_iter_i32
            )
            var px_off = row_base + col * 3
            for lane in range(W):
                var off = px_off + lane * 3
                out_ptr[unsafe_offset=off] = r_vec[lane]
                out_ptr[unsafe_offset=off + 1] = g_vec[lane]
                out_ptr[unsafe_offset=off + 2] = b_vec[lane]
            col += W

        while col < width:
            var cr_s = SIMD[DType.float32, 1](x_min + Float32(col) * x_step)
            var ci_s = SIMD[DType.float32, 1](ci_val)
            var r_s, g_s, b_s = _mandelbrot_color_simd[1](
                cr_s, ci_s, max_iter_i32
            )
            var off = row_base + col * 3
            out_ptr[unsafe_offset=off] = r_s[0]
            out_ptr[unsafe_offset=off + 1] = g_s[0]
            out_ptr[unsafe_offset=off + 2] = b_s[0]
            col += 1

    parallelize(render_row, height)
    return rgb^


def _compute_mandelbrot_gpu(
    width: Int,
    height: Int,
    max_iterations: Int,
    x_min: Float32,
    x_step: Float32,
    y_max: Float32,
    y_step: Float32,
    mut rgb: List[UInt8],
) raises -> String:
    comptime if not has_accelerator():
        raise Error("no GPU accelerator target available in this Mojo runtime")

    var total_bytes = width * height * 3
    var dev_name: String
    rgb.resize(total_bytes, UInt8(0))

    with DeviceContext() as ctx:
        dev_name = String(ctx.name())
        var dev_buf = ctx.enqueue_create_buffer[DType.uint8](total_bytes)
        var host_buf = ctx.enqueue_create_host_buffer[DType.uint8](total_bytes)

        comptime block_dim = 16
        var grid_x = (width + block_dim - 1) // block_dim
        var grid_y = (height + block_dim - 1) // block_dim

        ctx.enqueue_function[_mandelbrot_rgb_gpu_kernel](
            dev_buf,
            Int32(width),
            Int32(height),
            Int32(max_iterations),
            x_min,
            x_step,
            y_max,
            y_step,
            grid_dim=(grid_x, grid_y),
            block_dim=(block_dim, block_dim),
        )
        ctx.enqueue_copy(dst_buf=host_buf, src_buf=dev_buf)
        ctx.synchronize()

        var dst_ptr = rgb.unsafe_ptr()
        for i in range(total_bytes):
            dst_ptr[unsafe_offset=i] = host_buf[i]

    return dev_name


def compute_mandelbrot_rgb(
    config: MandelbrotConfig,
    mut stats: RenderStats,
) raises -> List[UInt8]:
    """Compute an interleaved RGB Mandelbrot buffer using CPU SIMD or GPU."""
    _validate_dimensions(config.width, config.height, config.max_iterations)
    var x_min, x_step, y_max, y_step = _viewport_bounds(
        config.width,
        config.height,
        config.center_x,
        config.center_y,
        config.span_x,
    )

    var t0 = perf_counter_ns()

    if config.backend == Backend.GPU or config.backend == Backend.AUTO:
        comptime if has_accelerator():
            try:
                var rgb_gpu = List[UInt8](capacity=config.width * config.height * 3)
                var dev_name = _compute_mandelbrot_gpu(
                    config.width,
                    config.height,
                    config.max_iterations,
                    x_min,
                    x_step,
                    y_max,
                    y_step,
                    rgb_gpu,
                )
                stats.backend_used = "gpu"
                stats.device_name = dev_name
                stats.compute_ms = Float64(perf_counter_ns() - t0) / 1_000_000.0
                return rgb_gpu^
            except err:
                if config.backend == Backend.GPU:
                    raise err^
        else:
            if config.backend == Backend.GPU:
                raise Error(
                    "GPU backend requested, but no GPU accelerator target is active in this build/environment."
                )

    var rgb_cpu = _compute_mandelbrot_cpu(
        config.width,
        config.height,
        config.max_iterations,
        x_min,
        x_step,
        y_max,
        y_step,
    )
    stats.backend_used = "cpu-simd"
    stats.device_name = "CPU (" + String(simd_width_of[DType.float32]()) + "-wide Float32 SIMD)"
    stats.compute_ms = Float64(perf_counter_ns() - t0) / 1_000_000.0
    return rgb_cpu^


def render_svga_jpeg(
    output_path: String,
    config: MandelbrotConfig = MandelbrotConfig(),
) raises -> RenderStats:
    """Render the Mandelbrot set to a JPEG image (800x600 SVGA by default)."""
    var total_t0 = perf_counter_ns()
    var stats = RenderStats()

    var rgb = compute_mandelbrot_rgb(config, stats)

    var enc_t0 = perf_counter_ns()
    stats.bytes_written = write_jpeg(
        output_path, rgb, config.width, config.height, config.quality
    )
    stats.encode_ms = Float64(perf_counter_ns() - enc_t0) / 1_000_000.0
    stats.total_ms = Float64(perf_counter_ns() - total_t0) / 1_000_000.0
    return stats^
