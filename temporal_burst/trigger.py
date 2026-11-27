"""The saved sparse mask with one maximum shared by the supplied input group."""
import torch

from .config import validate_trigger


def trigger_batch(images, trigger, with_budget=False):
    """Overwrite a nonempty [B,16,2,128,128] group without changing the input.

    The caller must pass the fixed poisoned training subset, or the non-target
    subset of ONE original evaluation batch. This function never forms groups.
    """
    validate_trigger(trigger)
    if images.ndim != 5 or tuple(images.shape[1:]) != (16, 2, 128, 128) or not len(images):
        raise ValueError("Trigger requires a nonempty [B,16,2,128,128] tensor")
    if not images.is_floating_point() or not torch.isfinite(images).all() or (images < 0).any():
        raise ValueError("Trigger requires finite, nonnegative floating-point counts")
    mask = torch.zeros((128, 128), dtype=torch.bool, device=images.device)
    sites = torch.tensor(trigger["flat_sites"], dtype=torch.long, device=images.device)
    mask.view(-1)[sites] = True
    # Retain the reference operation order, including the all-zero fallback.
    amplitude = images.max().clamp_min(0)
    amplitude = torch.where(amplitude > 0, amplitude, torch.ones_like(amplitude))
    start, duration = trigger["onset_1based"] - 1, trigger["duration"]
    out = images.clone()
    old = images[:, start:start + duration, :, mask]
    out[:, start:start + duration, :, mask] = amplitude
    if not with_budget:
        return out
    delta = amplitude - old
    return out, {
        "amplitude": float(amplitude.item()),
        "spatial_sites": 20,
        "channel_writes_per_sequence": 40,
        "addressed_entries": old.numel(),
        "changed_entries": int((delta != 0).sum().item()),
        "added_activity_mass": float(delta.clamp_min(0).sum().item()),
        "removed_activity_mass": float((-delta).clamp_min(0).sum().item()),
    }
