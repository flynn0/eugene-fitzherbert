"""Command-line interface for the Mojo Mandelbrot ASCII & SVGA JPEG renderer."""

from std.sys import argv

from mandelbrot import (
    SVGA_HEIGHT,
    SVGA_WIDTH,
    Backend,
    MandelbrotConfig,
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
        "      --benchmark            Print compute, encoding, and device timing info"
    )


def _next_arg(args: List[String], mut i: Int, flag: String) raises -> String:
    if i + 1 >= len(args):
        raise Error("missing value for " + flag)
    i += 1
    return args[i]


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
