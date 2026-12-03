"""Mojo Mandelbrot renderer package."""

from .jpeg import encode_rgb_jpeg, write_jpeg
from .renderer import (
    SVGA_HEIGHT,
    SVGA_WIDTH,
    Backend,
    MandelbrotConfig,
    RenderStats,
    compute_mandelbrot_rgb,
    render_ascii,
    render_svga_jpeg,
)
