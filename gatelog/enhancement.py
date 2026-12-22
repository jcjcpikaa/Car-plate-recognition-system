"""Module a - Image enhancement (Chapters 3 to 5).

Input : the grayscale image from the gate.
Output: a cleaner, higher-contrast grayscale image for the segmentation module.

Gate photos fail in different ways, so the module measures the image first and applies only the
steps it needs:
  noisy          -> 3x3 median filter
  dim or flat    -> histogram equalization
  not noisy      -> Laplacian sharpening, g = f + alpha * L
"""
from dataclasses import dataclass, field

import numpy as np

from .imaging import convolve, gaussian_kernel, histogram, to_uint8

LAPLACIAN = np.array([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], np.float32)

NOISE_LIMIT = 3.0        # above this the median filter is used
BRIGHTNESS_LIMIT = 85.0  # a darker mean grey level counts as dim
CONTRAST_LIMIT = 38.0    # a smaller standard deviation counts as flat
SHARPEN_ALPHA = 0.6


@dataclass
class Enhancement:
    image: np.ndarray
    steps: list = field(default_factory=list)   # (name, reason) for every step applied
    before: dict = field(default_factory=dict)
    after: dict = field(default_factory=dict)


def median_filter(gray):
    """Replace each pixel with the median of its 3x3 neighbourhood: removes isolated noise pixels
    without blurring edges the way a mean filter does."""
    rows, cols = gray.shape
    padded = np.pad(gray, 1, mode="edge")
    neighbours = np.stack([padded[i:i + rows, j:j + cols] for i in range(3) for j in range(3)])
    return np.partition(neighbours, 4, axis=0)[4]


def histogram_equalization(gray):
    """s_k = (L - 1) * sum_{j=0..k} p_r(r_j), with L = 256 grey levels."""
    cdf = np.cumsum(histogram(gray)) / gray.size
    return to_uint8(255 * cdf)[gray]


def sharpen(gray, alpha=SHARPEN_ALPHA):
    """Smooth lightly, then g = f + alpha * L, clipped to 0-255 (Laplacian, 4-neighbour kernel)."""
    smooth = convolve(gray, gaussian_kernel(3, 0.85))
    return to_uint8(smooth + alpha * convolve(smooth, LAPLACIAN))


def measure(gray):
    """Numbers that describe the picture quality, used to choose the steps and to show the effect."""
    values = gray.astype(np.float32)
    return {
        "brightness": float(values.mean()),
        "contrast": float(values.std()),
        # typical distance of a pixel from the median of its neighbours
        "noise": float(np.median(np.abs(values - median_filter(gray)))),
        # average change between neighbouring pixels
        "sharpness": float((np.abs(np.diff(values, axis=1)).mean() + np.abs(np.diff(values, axis=0)).mean()) / 2),
    }


def unchanged(gray):
    """Used to test the program without this module."""
    quality = measure(gray)
    return Enhancement(gray, [], quality, quality)


def enhance(gray, force_equalize=False):
    """Run the steps this image needs and report why each one was chosen."""
    result = Enhancement(gray, before=measure(gray))
    quality = result.before
    image = gray
    if quality["noise"] >= NOISE_LIMIT:
        image = median_filter(image)
        result.steps.append(("Median filter 3x3", f"noise {quality['noise']:.1f} is at or above {NOISE_LIMIT:.0f}"))
    dim = quality["brightness"] < BRIGHTNESS_LIMIT
    flat = quality["contrast"] < CONTRAST_LIMIT
    if dim or flat or force_equalize:
        reason = (f"brightness {quality['brightness']:.0f} is below {BRIGHTNESS_LIMIT:.0f}" if dim else
                  f"contrast {quality['contrast']:.0f} is below {CONTRAST_LIMIT:.0f}" if flat else
                  "no plate was found without it")
        image = histogram_equalization(image)
        result.steps.append(("Histogram equalization", reason))
    if quality["noise"] < NOISE_LIMIT:
        image = sharpen(image)
        result.steps.append((f"Laplacian sharpening, alpha {SHARPEN_ALPHA}", "low noise, so edges can be strengthened"))
    result.image = image
    result.after = measure(image)
    return result
