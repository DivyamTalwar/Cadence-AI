"""Cadence-specific primitives for adaptive and calibrated token patches."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import torch
import torch.nn.functional as F


def choose_patch_lengths(
    entropy: torch.Tensor,
    *,
    thresholds: tuple[float, float, float] = (1.0, 2.0, 3.0),
    lengths: tuple[int, int, int, int] = (8, 4, 2, 1),
) -> torch.Tensor:
    """Map token-boundary entropy to patch lengths on the active device.

    Low entropy receives wider patches; high entropy receives narrower patches
    so the model spends autoregressive decisions where uncertainty is highest.
    """
    if len(thresholds) != 3 or len(lengths) != 4:
        raise ValueError("three thresholds and four patch lengths are required")
    if tuple(sorted(thresholds)) != thresholds:
        raise ValueError("thresholds must be increasing")
    if any(length < 1 for length in lengths):
        raise ValueError("patch lengths must be positive")
    boundaries = torch.tensor(thresholds, device=entropy.device, dtype=entropy.dtype)
    buckets = torch.bucketize(entropy.contiguous(), boundaries)
    choices = torch.tensor(lengths, device=entropy.device, dtype=torch.long)
    return choices[buckets]


class RefinementAction(IntEnum):
    ACCEPT = 0
    RESAMPLE = 1
    SPLIT = 2


@dataclass(frozen=True)
class RefinementPolicy:
    resample_threshold: float = 0.35
    split_threshold: float = 0.70

    def decide(self, uncertainty: torch.Tensor, patch_lengths: torch.Tensor) -> torch.Tensor:
        """Return ACCEPT/RESAMPLE/SPLIT under a monotonic uncertainty policy."""
        if self.resample_threshold < 0 or self.split_threshold <= self.resample_threshold:
            raise ValueError("refinement thresholds must be positive and increasing")
        actions = torch.full_like(patch_lengths, int(RefinementAction.ACCEPT))
        actions = torch.where(
            uncertainty >= self.resample_threshold,
            torch.full_like(actions, int(RefinementAction.RESAMPLE)),
            actions,
        )
        actions = torch.where(
            (uncertainty >= self.split_threshold) & (patch_lengths > 1),
            torch.full_like(actions, int(RefinementAction.SPLIT)),
            actions,
        )
        return actions


def cross_granularity_consistency_loss(
    patch_token_logits: torch.Tensor,
    teacher_token_logits: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Distill token-level semantics into decoded continuous patches."""
    if patch_token_logits.shape != teacher_token_logits.shape:
        raise ValueError("patch and teacher logits must have identical shapes")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    student = F.log_softmax(patch_token_logits / temperature, dim=-1)
    teacher = F.softmax(teacher_token_logits.detach() / temperature, dim=-1)
    return F.kl_div(student, teacher, reduction="batchmean") * (temperature**2)
