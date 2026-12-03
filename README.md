# Mandelbrot in Mojo 🔥

[![License](https://img.shields.io/github/license/flynn0/eugene-fitzherbert)](LICENSE)
[![Release](https://img.shields.io/github/v/release/flynn0/eugene-fitzherbert)](https://github.com/flynn0/eugene-fitzherbert/releases/latest)

A high-performance Mandelbrot set renderer written in **Mojo** (`mojo 1.2` / `max 26.7`), migrated from the original pure-Python ASCII renderer. Supports classic terminal **ASCII** output as well as **800×600 SVGA JPEG** image generation using **multi-core CPU SIMD** and **GPU acceleration** (`max.gpu`), with a zero-dependency pure-Mojo baseline JPEG encoder.

![SVGA Mandelbrot rendered in Mojo](assets/mandelbrot_svga.jpg)

*Default 800×600 SVGA render (`300` iterations, quality `94`, cosine smooth-escape palette) computed in `3.00 ms` on CPU using 8-wide `Float32` SIMD and encoded to JPEG in pure Mojo (`140,273 bytes`).*

## Features

- **Pure Mojo implementation**: Zero runtime dependency on Python or external image libraries (`libjpeg`, Pillow, etc.).
- **Unified CPU SIMD + GPU compute kernel**: A single parameterized kernel (`_mandelbrot_color_simd[W]`) compiles to:
  - **CPU (`cpu-simd`)**: Multi-core row parallelism via `max.algorithm.parallelize` combined with `SIMD[DType.float32, simd_width]` vectorization (8-wide AVX2 on x86_64).
  - **GPU (`gpu`)**: Native accelerator dispatch via `max.gpu.host.DeviceContext` and 2D `(16×16)` thread blocks (`sm_86`, `sm_90`, `gfx1100`, Apple Metal, etc.).
- **Pure Mojo Baseline JPEG Encoder**: Converts RGB buffers to YCbCr 4:4:4 JFIF `.jpg` files via separable 2D Forward DCT and standard Annex K Huffman coding (`mandelbrot/jpeg.mojo`).
- **Backwards-compatible ASCII mode**: Terminal ASCII rendering remains the default when no image output flag is supplied.

## Installation

Install Mojo and MAX using `pip` or `pixi`:

```sh
python -m venv .venv
.venv/bin/pip install mojo max
```

Or with [Pixi](https://pixi.sh/):

```sh
pixi install
```

## Usage

### Terminal ASCII (default)

```sh
mojo run -I . main.mojo
mojo run -I . main.mojo --width 100 --height 30 --iterations 150
```

Example output (`--width 40 --height 12`):

```text
                        ..              
                       :@@.             
                   @-@@@@@@@@.-.        
                  @@@@@@@@@@@@@         
           @+@@..@@@@@@@@@@@@@@.        
        .:@@@@@@@@@@@@@@@@@@@@@         
        .:@@@@@@@@@@@@@@@@@@@@@         
           @+@@..@@@@@@@@@@@@@@.        
                  @@@@@@@@@@@@@         
                   @-@@@@@@@@.-.        
                       :@@.             
                        ..              
```

### SVGA JPEG (`800×600`) with CPU or GPU Acceleration

```sh
# Auto-select GPU when available, otherwise multi-core CPU SIMD
mojo run -I . main.mojo --svga --benchmark -o assets/mandelbrot_svga.jpg

# Force multi-core CPU SIMD backend
mojo run -I . main.mojo --svga --backend cpu --benchmark -o mandelbrot_cpu.jpg

# Force GPU accelerator backend
mojo run -I . main.mojo --svga --backend gpu --benchmark -o mandelbrot_gpu.jpg

# Zoom into Seahorse Valley (800x600 SVGA, 512 iterations)
mojo run -I . main.mojo --svga --center-x -0.743643887 --center-y 0.131825904 --span-x 0.015 --iterations 512 --quality 94 --benchmark -o assets/seahorse_svga.jpg
```

### Build a Native Executable

Compile a standalone native binary (with optional target GPU architecture):

```sh
# Host CPU + auto-detected accelerator
mojo build -I . main.mojo -o mandelbrot-cli

# Target an NVIDIA Ampere GPU (e.g. RTX 3060 Ti / A10)
mojo build --target-accelerator sm_86 -I . main.mojo -o mandelbrot-cli
```

### Run Tests

```sh
mojo run -I . tests/test_mandelbrot.mojo
```

## Project Structure

- `main.mojo` — CLI entry point for ASCII and SVGA JPEG rendering.
- `mandelbrot/__init__.mojo` — Mojo package exports.
- `mandelbrot/renderer.mojo` — ASCII renderer, shared SIMD/GPU Mandelbrot kernel, CPU `parallelize` runner, and `DeviceContext` GPU launcher.
- `mandelbrot/jpeg.mojo` — Pure-Mojo baseline JFIF/JPEG encoder.
- `tests/test_mandelbrot.mojo` — Mojo `TestSuite` unit and integration tests.
- `assets/` — Pre-rendered SVGA JPEG examples (`mandelbrot_svga.jpg` and `seahorse_svga.jpg`).
- `index.html` — GitHub Pages showcase with technical details on Mojo SIMD & GPU acceleration.
