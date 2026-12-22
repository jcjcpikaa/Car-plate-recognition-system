"""Shared image helpers (loading, grayscale, convolution, histograms).

Most of these come from the Assignment 1 code, so the formulas are the ones used there.
Grayscale images are 2-D uint8 arrays; colour images are H x W x 3 uint8 RGB arrays.
"""
import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 1280  # longest side of the working image


def load_image(path, max_side=MAX_SIDE):
    """Return (working RGB array, original (width, height)). Large photos are shrunk to max_side."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        original_size = image.size
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return np.asarray(image, dtype=np.uint8).copy(), original_size


def to_uint8(image):
    return np.clip(np.round(image), 0, 255).astype(np.uint8)


def to_gray(rgb):
    """Y = 0.299R + 0.587G + 0.114B, rounded to the nearest integer."""
    return to_uint8(rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32))


def histogram(gray):
    """Number of pixels at each of the 256 grey levels."""
    return np.bincount(gray.ravel(), minlength=256)


def gaussian_kernel(size, sigma):
    """G(s, t) = exp(-(s^2 + t^2) / (2 sigma^2)), normalised so the weights sum to 1."""
    r = np.arange(size) - size // 2
    g = np.exp(-(r ** 2) / (2.0 * sigma ** 2))
    kernel = np.outer(g, g)
    return kernel / kernel.sum()


def convolve(image, kernel):
    """2-D convolution. Borders are replicated so the output keeps the input size."""
    kernel = kernel[::-1, ::-1]  # convolution = correlation with the kernel rotated by 180 degrees
    kh, kw = kernel.shape
    rows, cols = image.shape
    padded = np.pad(image.astype(np.float32), ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode="edge")
    out = np.zeros((rows, cols), np.float32)
    for i in range(kh):
        for j in range(kw):
            if kernel[i, j]:
                out += np.float32(kernel[i, j]) * padded[i:i + rows, j:j + cols]
    return out


def local_mean(image, window):
    """Mean of the window x window neighbourhood of every pixel.

    The running sums S(y, x) = sum of all pixels above and to the left give any window's total
    from four look-ups, so a large window costs the same as a small one."""
    half = window // 2
    padded = np.pad(image.astype(np.float64), half, mode="edge")
    sums = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1))
    sums[1:, 1:] = padded.cumsum(axis=0).cumsum(axis=1)
    size = 2 * half + 1
    total = sums[size:, size:] - sums[:-size, size:] - sums[size:, :-size] + sums[:-size, :-size]
    return total / (size * size)


SOBEL_X = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], np.float32)
SOBEL_Y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], np.float32)


def sobel(image):
    """Gradient magnitude M = sqrt(Sx^2 + Sy^2) and direction in degrees [0, 360)."""
    # correlation form, as in the Chapter 7 worked example: rotate the kernels back
    sx = convolve(image, SOBEL_X[::-1, ::-1])
    sy = convolve(image, SOBEL_Y[::-1, ::-1])
    return np.hypot(sx, sy), np.degrees(np.arctan2(sy, sx)) % 360
