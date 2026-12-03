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

# Zoom into Elephant Valley (800x600 SVGA, 16,384 iterations)
mojo run -I . main.mojo --svga --center-x 0.2745 --center-y 0.0048 --span-x 0.0085 --iterations 16384 --quality 94 --benchmark -o assets/elephant_svga.jpg

# Zoom into the Period-3 Antenna Mini-Brot (800x600 SVGA, 24,576 iterations)
mojo run -I . main.mojo --svga --center-x -0.1575 --center-y 1.0328 --span-x 0.024 --iterations 24576 --quality 94 --benchmark -o assets/minibrot_svga.jpg

# Run built-in CPU SIMD vs GPU comparison across all 4 SVGA presets
mojo run -I . main.mojo --compare
```

### Benchmark Progression (800×600 SVGA)

Measured on an **Intel Core i7-8700** (6C/12T, 8-wide `Float32` SIMD) vs. **NVIDIA GeForce RTX 3060 Ti** (Driver `595.112.07`, CUDA `13.2`), warm kernel timings via `--compare`:

| Preset | Max Iterations | CPU SIMD (JIT / `sm_86`) | RTX 3060 Ti GPU | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| Full Set | 300 | 3.02 ms / 4.36 ms | 1.01 ms / 0.98 ms | **3.0× / 4.4×** |
| Seahorse Valley | 512 | 12.58 ms / 16.24 ms | 1.16 ms / 1.15 ms | **10.8× / 14.1×** |
| Elephant Valley | 16,384 | 71.73 ms / 72.97 ms | 2.68 ms / 2.63 ms | **26.8× / 27.8×** |
| Antenna Mini-Brot | 24,576 | 372.00 ms / 376.92 ms | 8.56 ms / 8.65 ms | **43.5× / 43.6×** |

*(Note: GPU timings include device-to-host transfer of the `1.44 MB` RGB frame after a one-time warmup; cold first-launch CUDA JIT compilation takes ~580 ms.)*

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
- `assets/` — Pre-rendered SVGA JPEG examples (`mandelbrot_svga.jpg`, `seahorse_svga.jpg`, `elephant_svga.jpg`, and `minibrot_svga.jpg`).
- `index.html` — GitHub Pages showcase with technical details on Mojo SIMD & GPU acceleration.
