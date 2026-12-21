# ruff: noqa: F722 F821

"""
Multi-Resolution Short-Time Fourier Transform (MR-STFT) loss.

This module implements the MR-STFT (a.k.a. perceptual) loss that is added on top
of the mel-spectrogram loss of the F5-TTS training loop.

Design notes:

- Only PyTorch's standard ``torch.stft`` is used, so no external STFT backend
  (librosa, torchaudio, ...) is required.
- The STFT is evaluated at several resolutions (multi-resolution), and the
  per-resolution losses are averaged.
- A frame ``mask`` (in signal time steps) can be passed so padded or
  out-of-span frames do not contribute to the loss.
- The target (reference) STFT is computed without building an autograd graph
  when the target does not require gradients, which keeps memory usage low.
"""

from __future__ import annotations

from typing import Sequence

import torch


# STFT settings for each resolution: (n_fft, hop_length, win_length)
MR_STFT_RESOLUTIONS: Sequence[tuple[int, int, int]] = (
    (512, 256, 512),
    (1024, 256, 1024),
)


def _stft_magnitude(x: torch.Tensor, n_fft: int, hop_length: int, win_length: int) -> torch.Tensor:
    """Magnitude spectrogram of ``x`` along its last (time) dimension.

    Args:
        x: (..., n) tensor, the last dimension is treated as time.
        n_fft, hop_length, win_length: STFT settings.

    Returns:
        (..., n_freq, n_frames) tensor.
    """
    window = torch.hann_window(win_length, device=x.device, dtype=x.dtype)
    spec = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        onesided=True,
        return_complex=True,
    )
    # spec is complex; keep the magnitude (the perceptual target).
    return torch.abs(spec)


def _frame_validity(
    frame_valid: torch.Tensor,
    n: int,
    n_fft: int,
    hop_length: int,
    num_frames: int,
) -> torch.Tensor:
    """Map a per-signal-sample mask (R, n) to a per-STFT-frame mask (R, num_frames).

    Frame ``f`` covers signal samples ``[f*hop_length - n_fft//2, f*hop_length - n_fft//2 + n_fft)``
    (center=True STFT), so frame ``f`` is valid if any of those samples is selected.
    """
    if num_frames <= 0:
        return torch.zeros(frame_valid.shape[0], 0, dtype=torch.bool, device=frame_valid.device)

    pad_left = n_fft // 2
    frame_start = torch.arange(num_frames, dtype=torch.long) * hop_length
    lo = (frame_start - pad_left).clamp(0, n)
    hi = (frame_start - pad_left + n_fft).clamp(0, n)

    # prefix counts: cs[:, k] = number of selected samples in [0, k)
    cs = torch.zeros(frame_valid.shape[0], n + 1, dtype=torch.long, device=frame_valid.device)
    cs[:, 1:] = frame_valid.to(torch.long).cumsum(dim=1)
    count = cs[:, hi] - cs[:, lo]  # (R, num_frames)
    return count > 0


def mr_stft_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
    n_fft_list: Sequence[tuple[int, int, int]] | None = None,
    reduction: str = "mse",
) -> torch.Tensor:
    """MR-STFT (perceptual) loss between ``pred`` and ``target``.

    Args:
        pred: model output, shape (b, n, d).
        target: reference, shape (b, n, d) (must have the same shape as ``pred``).
        mask: optional (b, n) bool mask; only frames whose analysis window
            overlaps a selected sample contribute to the loss.
        n_fft_list: sequence of (n_fft, hop_length, win_length) tuples; defaults
            to :data:`MR_STFT_RESOLUTIONS`.
        reduction: "mse" (mean squared difference of magnitudes) or "l1"
            (mean absolute difference of magnitudes).

    Returns:
        A 0-dim tensor with the (resolution-averaged) MR-STFT loss.
    """
    if pred.shape != target.shape:
        raise ValueError(
            f"pred and target must have the same shape, got {tuple(pred.shape)} and {tuple(target.shape)}"
        )
    if pred.dim() != 3:
        raise ValueError(f"pred and target must be rank 3 (b, n, d), got shape {tuple(pred.shape)}")
    if reduction not in ("mse", "l1"):
        raise ValueError(f"unsupported reduction {reduction!r}, expected 'mse' or 'l1'")
    if n_fft_list is None:
        n_fft_list = MR_STFT_RESOLUTIONS
    if len(n_fft_list) == 0:
        raise ValueError("n_fft_list must contain at least one (n_fft, hop_length, win_length) tuple")

    b, n, d = pred.shape

    # Flatten (b, n, d) into rows of independent 1-D signals: (b*d, n).
    # Row r corresponds to batch element r // d and channel r % d.
    pred_flat = pred.permute(0, 2, 1).reshape(b * d, n)
    target_flat = target.permute(0, 2, 1).reshape(b * d, n)

    # Per-row sample mask (R, n), all-ones if no mask is given.
    if mask is not None:
        if tuple(mask.shape) != (b, n):
            raise ValueError(f"mask must have shape ({b}, {n}), got {tuple(mask.shape)}")
        mask = mask.to(device=pred.device)
        row_index = torch.arange(b * d, device=pred.device) // d
        frame_valid = mask[row_index]  # (b*d, n)
    else:
        frame_valid = torch.ones(b * d, n, dtype=torch.bool, device=pred.device)

    # torch.stft needs at least n_fft samples; pad short sequences.
    max_n_fft = max(n_fft for n_fft, _, _ in n_fft_list)
    if n < max_n_fft:
        pad_len = max_n_fft - n
        pred_flat = torch.nn.functional.pad(pred_flat, (0, pad_len))
        target_flat = torch.nn.functional.pad(target_flat, (0, pad_len))

    per_resolution_losses = []
    for n_fft, hop_length, win_length in n_fft_list:
        # The target is a reference signal: compute its STFT without autograd
        # graph (unless the target itself requires gradients).
        if target.requires_grad:
            target_spec = _stft_magnitude(target_flat, n_fft, hop_length, win_length)
        else:
            with torch.no_grad():
                target_spec = _stft_magnitude(target_flat, n_fft, hop_length, win_length)

        # The prediction needs gradients, so its STFT is kept in the graph.
        pred_spec = _stft_magnitude(pred_flat, n_fft, hop_length, win_length)

        # Number of STFT frames (same for pred and target).
        num_frames = pred_spec.shape[-1]

        # Map the sample mask to frame masks for this resolution.
        frame_valid_frames = _frame_validity(frame_valid, n, n_fft, hop_length, num_frames)

        diff = pred_spec - target_spec
        if reduction == "mse":
            diff = diff.pow(2)
        else:
            diff = diff.abs()

        if frame_valid_frames.any():
            # Keep only frames selected by the mask. `valid` broadcasts over
            # the frequency dimension: each valid (row, frame) has n_freq entries.
            valid = frame_valid_frames[:, None, :].to(diff.dtype)  # (R, 1, T)
            num = (diff * valid).sum()
            den = valid.sum() * diff.shape[1]
            res = num / den
            per_resolution_losses.append(res)
        # else: no frame is selected, so this resolution contributes nothing

    if not per_resolution_losses:
        return pred.new_zeros(())

    # Average the per-resolution losses.
    return torch.stack(per_resolution_losses).mean()
