"""Command-line interface for the Mojo Mandelbrot ASCII & SVGA JPEG renderer."""

from std.sys import argv

from mandelbrot import (
    SVGA_HEIGHT,
    SVGA_WIDTH,
    Backend,
    MandelbrotConfig,
    RenderStats,
    compute_mandelbrot_rgb,
    render_ascii,
    render_svga_jpeg,
)


def _print_help():
    print(
        "Mojo Mandelbrot Renderer (ASCII & SVGA JPEG with CPU SIMD / GPU)\n"
        "\n"
        "USAGE:\n"
        "  mojo run main.mojo [OPTIONS]\n"
        "\n"
        "OPTIONS:\n"
        "  -h, --help                 Show this help message and exit\n"
        "  -o, --output <PATH>        Render JPEG output to PATH (defaults to 800x600 SVGA)\n"
        "      --svga                 Render 800x600 SVGA JPEG (default path: mandelbrot_svga.jpg)\n"
        "      --width <INT>          Output width (default: 80 ASCII, 800 SVGA JPEG)\n"
        "      --height <INT>         Output height (default: 24 ASCII, 600 SVGA JPEG)\n"
        "      --iterations <INT>     Max iterations per point (default: 100 ASCII, 256 JPEG)\n"
        "      --backend <MODE>       Compute backend: auto | cpu | gpu (default: auto)\n"
        "      --center-x <FLOAT>     Real center coordinate for JPEG (default: -0.68)\n"
        "      --center-y <FLOAT>     Imaginary center coordinate for JPEG (default: 0.0)\n"
        "      --span-x <FLOAT>       Horizontal complex-plane span for JPEG (default: 3.1)\n"
        "      --quality <INT>        JPEG quality 1..100 (default: 92)\n"
        "      --benchmark            Print compute, encoding, and device timing info\n"
        "      --compare              Run CPU SIMD vs GPU benchmark across all 4 SVGA presets"
    )


def _next_arg(args: List[String], mut i: Int, flag: String) raises -> String:
    if i + 1 >= len(args):
        raise Error("missing value for " + flag)
    i += 1
    return args[i]


def _format_ms(ms: Float64) -> String:
    var rounded = Int(ms * 100.0 + 0.5)
    var whole = rounded // 100
    var frac = rounded % 100
    var frac_str = ("0" + String(frac)) if frac < 10 else String(frac)
    return String(whole) + "." + frac_str + " ms"


def _run_compare() raises:
    var names: List[String] = [
        "Full Set",
        "Seahorse Valley",
        "Elephant Valley",
        "Antenna Mini-Brot",
    ]
    var cxs: List[Float64] = [-0.68, -0.743643887, 0.2745, -0.1575]
    var cys: List[Float64] = [0.0, 0.131825904, 0.0048, 1.0328]
    var spans: List[Float64] = [3.1, 0.015, 0.0085, 0.024]
    var iters: List[Int] = [300, 512, 16384, 24576]

    # Warm up CPU thread pool
    var warmup_stats = RenderStats()
    _ = compute_mandelbrot_rgb(
        MandelbrotConfig(width=64, height=64, max_iterations=64, backend=Backend.CPU),
        warmup_stats,
    )

    var gpu_available = False
    var gpu_device: String
    try:
        var gpu_warmup = RenderStats()
        _ = compute_mandelbrot_rgb(
            MandelbrotConfig(width=64, height=64, max_iterations=64, backend=Backend.GPU),
            gpu_warmup,
        )
        gpu_available = True
        gpu_device = gpu_warmup.device_name
    except err:
        var err_lines = String(err).split("\n")
        gpu_device = String(err_lines[0]) if len(err_lines) > 0 else String("unavailable")

    print("SVGA (800x600) Compute Benchmark Comparison")
    print("CPU: " + warmup_stats.device_name)
    if gpu_available:
        print("GPU: " + gpu_device)
    else:
        print("GPU: unavailable (" + gpu_device + ")")
    print("")
    print("Preset             | Max Iters | CPU SIMD     | GPU          | Speedup")
    print("-------------------+-----------+--------------+--------------+--------")

    for idx in range(len(names)):
        var cpu_stats = RenderStats()
        _ = compute_mandelbrot_rgb(
            MandelbrotConfig(
                width=SVGA_WIDTH,
                height=SVGA_HEIGHT,
                max_iterations=iters[idx],
                center_x=cxs[idx],
                center_y=cys[idx],
                span_x=spans[idx],
                backend=Backend.CPU,
            ),
            cpu_stats,
        )

        var gpu_col = String("n/a")
        var speedup_col = String("n/a")
        if gpu_available:
            var gpu_stats = RenderStats()
            _ = compute_mandelbrot_rgb(
                MandelbrotConfig(
                    width=SVGA_WIDTH,
                    height=SVGA_HEIGHT,
                    max_iterations=iters[idx],
                    center_x=cxs[idx],
                    center_y=cys[idx],
                    span_x=spans[idx],
                    backend=Backend.GPU,
                ),
                gpu_stats,
            )
            gpu_col = _format_ms(gpu_stats.compute_ms)
            if gpu_stats.compute_ms > 0.0:
                var ratio = Int((cpu_stats.compute_ms / gpu_stats.compute_ms) * 10.0 + 0.5)
                speedup_col = String(ratio // 10) + "." + String(ratio % 10) + "x"

        var name_pad = names[idx]
        while name_pad.byte_length() < 18:
            name_pad += " "
        var iter_pad = String(iters[idx])
        while iter_pad.byte_length() < 9:
            iter_pad += " "
        var cpu_pad = _format_ms(cpu_stats.compute_ms)
        while cpu_pad.byte_length() < 12:
            cpu_pad += " "
        while gpu_col.byte_length() < 12:
            gpu_col += " "

        print(name_pad + " | " + iter_pad + " | " + cpu_pad + " | " + gpu_col + " | " + speedup_col)


def main() raises:
    var raw_args = argv()
    var args = List[String](capacity=len(raw_args))
    for k in range(len(raw_args)):
        args.append(String(raw_args[k]))
    var width_set = False
    var height_set = False
    var iter_set = False
    var svga_mode = False
    var benchmark = False
    var compare_mode = False

    var width = 80
    var height = 24
    var iterations = 100
    var output_path = String("")
    var backend = Backend.AUTO
    var center_x = -0.68
    var center_y = 0.0
    var span_x = 3.1
    var quality = 92

    var i = 1
    while i < len(args):
        var arg = args[i]
        if arg == "-h" or arg == "--help":
            _print_help()
            return
        elif arg == "--svga":
            svga_mode = True
        elif arg == "--benchmark":
            benchmark = True
        elif arg == "--compare":
            compare_mode = True
        elif arg == "-o" or arg == "--output":
            output_path = _next_arg(args, i, arg)
            svga_mode = True
        elif arg == "--width":
            width = Int(_next_arg(args, i, arg))
            width_set = True
        elif arg == "--height":
            height = Int(_next_arg(args, i, arg))
            height_set = True
        elif arg == "--iterations":
            iterations = Int(_next_arg(args, i, arg))
            iter_set = True
        elif arg == "--backend":
            backend = Backend.from_str(_next_arg(args, i, arg))
        elif arg == "--center-x":
            center_x = Float64(_next_arg(args, i, arg))
        elif arg == "--center-y":
            center_y = Float64(_next_arg(args, i, arg))
        elif arg == "--span-x":
            span_x = Float64(_next_arg(args, i, arg))
        elif arg == "--quality":
            quality = Int(_next_arg(args, i, arg))
        else:
            raise Error("unknown option: " + arg + " (run with --help)")
        i += 1

    if compare_mode:
        _run_compare()
        return

    if svga_mode:
        if output_path == "":
            output_path = "mandelbrot_svga.jpg"
        if not width_set:
            width = SVGA_WIDTH
        if not height_set:
            height = SVGA_HEIGHT
        if not iter_set:
            iterations = 256

        var config = MandelbrotConfig(
            width=width,
            height=height,
            max_iterations=iterations,
            center_x=center_x,
            center_y=center_y,
            span_x=span_x,
            quality=quality,
            backend=backend,
        )
        var stats = render_svga_jpeg(output_path, config)
        print(
            "Saved "
            + output_path
            + " ("
            + String(width)
            + "x"
            + String(height)
            + ", "
            + String(stats.bytes_written)
            + " bytes) via "
            + stats.backend_used
        )
        if benchmark:
            print(
                "Device: "
                + stats.device_name
                + " | compute: "
                + String(stats.compute_ms)
                + " ms | jpeg encode: "
                + String(stats.encode_ms)
                + " ms | total: "
                + String(stats.total_ms)
                + " ms"
            )
    else:
        print(render_ascii(width, height, iterations))
