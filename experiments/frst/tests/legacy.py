"""The pipeline's FRST as it was before the winner of the FRST experiment was ported.

This is the implementation that the results of the first rounds of the FRST
experiment called ``pipeline`` and that the experiment now calls ``original``.
It is kept here, outside the project, as the reference that ``FrstSpec()`` must
reproduce, so that those results stay comparable.
"""

import math

import numpy as np
import torch
import torchvision.transforms.functional as F

from experiments.frst.variants import (
    ORIGINAL_ALPHA,
    ORIGINAL_BLUR_FACTOR,
    ORIGINAL_RADII,
)


def original_frst(volume: np.ndarray) -> np.ndarray:
    """Apply the original slice-wise FRST: four radii, per-slice normalization."""
    volume_tensor = torch.from_numpy(np.asarray(volume)).float()
    height, width, _ = volume_tensor.shape
    slices = volume_tensor.permute(2, 0, 1)
    slice_count = slices.shape[0]

    grad_y, grad_x = torch.gradient(slices, dim=(1, 2))
    g_norm = torch.sqrt(grad_x**2 + grad_y**2)

    significant = g_norm > 0
    grad_x_significant = grad_x[significant]
    grad_y_significant = grad_y[significant]
    g_norm_significant = g_norm[significant]

    coords = torch.nonzero(significant)
    nn = coords[:, 0]
    yy = coords[:, 1]
    xx = coords[:, 2]

    offset = int(math.ceil(max(ORIGINAL_RADII)))
    out_height = height + 2 * offset
    out_width = width + 2 * offset

    output = torch.zeros(
        (slice_count, out_height, out_width), dtype=volume_tensor.dtype
    )

    for radius in ORIGINAL_RADII:
        orientation = torch.zeros(
            (slice_count, out_height, out_width), dtype=volume_tensor.dtype
        )
        magnitude = torch.zeros(
            (slice_count, out_height, out_width), dtype=volume_tensor.dtype
        )
        gp_y = torch.round((grad_y_significant / g_norm_significant) * radius).long()
        gp_x = torch.round((grad_x_significant / g_norm_significant) * radius).long()

        pos_y = yy + gp_y + offset
        pos_x = xx + gp_x + offset

        idx_bright = nn * (out_height * out_width) + pos_y * out_width + pos_x
        orientation.view(-1).scatter_add_(
            0, idx_bright, torch.ones_like(idx_bright, dtype=volume_tensor.dtype)
        )
        magnitude.view(-1).scatter_add_(0, idx_bright, g_norm_significant)

        orientation = _normalize_slicewise(torch.abs(orientation))
        magnitude = _normalize_slicewise(torch.abs(magnitude))

        response = (orientation**ORIGINAL_ALPHA) * magnitude

        sigma = radius * ORIGINAL_BLUR_FACTOR
        rad_int = int(4.0 * sigma + 0.5)
        kernel_size = 2 * rad_int + 1

        response = response.unsqueeze(1)
        response = F.gaussian_blur(
            response, kernel_size=[kernel_size, kernel_size], sigma=[sigma, sigma]
        )
        output += response.squeeze(1)

    output = output / len(ORIGINAL_RADII)
    output = output[:, offset:-offset, offset:-offset]
    return output.permute(1, 2, 0).numpy()


def _normalize_slicewise(tensor: torch.Tensor) -> torch.Tensor:
    """Scale each 2D tensor slice independently to the zero-to-one range."""
    t_min = tensor.amin(dim=(1, 2), keepdim=True)
    t_max = tensor.amax(dim=(1, 2), keepdim=True)

    tensor = tensor - t_min
    t_range = t_max - t_min

    return torch.where(t_range > 0, tensor / t_range, tensor)
