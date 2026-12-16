"""
Heatmap module for GeoUpscale.
 - enhancement_heatmap(): where the model added detail vs bicubic zoom
 - error_heatmap():       where the output differs from a true HR image
"""
import numpy as np
from PIL import Image


def _to_float(img):
    """PIL image -> float32 array in [0, 1], shape (H, W, 3)."""
    return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0


def _jet_colormap(v):
    """Map values in [0, 1] to blue -> cyan -> green -> yellow -> red (no matplotlib needed)."""
    v = np.clip(v, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0, 1)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0, 1)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def _diff_to_heatmap(diff, clip_percentile=99):
    """Collapse channels, normalise to [0, 1], return (colour heatmap PIL, normalised map)."""
    d = diff.mean(axis=-1)                       # average over R, G, B
    hi = np.percentile(d, clip_percentile)       # ignore a few extreme pixels
    d = d / hi if hi > 1e-8 else d
    d = np.clip(d, 0, 1)
    return Image.fromarray(_jet_colormap(d)), d


def enhancement_heatmap(input_img, output_img, alpha=0.5):
    """
    input_img : PIL image given to the model (H x W)
    output_img: PIL image produced by the model (4H x 4W)
    returns   : (heatmap, overlay, stats dict)
    """
    bicubic = input_img.convert("RGB").resize(output_img.size, Image.BICUBIC)
    diff = np.abs(_to_float(output_img) - _to_float(bicubic))
    heatmap, norm = _diff_to_heatmap(diff)
    overlay = Image.blend(output_img.convert("RGB"), heatmap, alpha)
    stats = {
        "mean_change": float(diff.mean()),
        "max_change": float(diff.max()),
        "high_change_area_%": float((norm > 0.6).mean() * 100),
    }
    return heatmap, overlay, stats


def error_heatmap(output_img, truth_img, alpha=0.5):
    """Same idea, but compares the output with a true high-resolution image."""
    truth = truth_img.convert("RGB").resize(output_img.size, Image.BICUBIC)
    diff = np.abs(_to_float(output_img) - _to_float(truth))
    heatmap, norm = _diff_to_heatmap(diff)
    overlay = Image.blend(output_img.convert("RGB"), heatmap, alpha)
    mse = float((diff ** 2).mean())
    psnr = float(10 * np.log10(1.0 / mse)) if mse > 0 else float("inf")
    stats = {"mean_error": float(diff.mean()), "psnr_dB": psnr}
    return heatmap, overlay, stats
