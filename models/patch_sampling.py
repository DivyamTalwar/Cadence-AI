"""Device-native utilities for selecting decoded token patches."""

from __future__ import annotations

import math

import torch


def _log_combinations(counts: torch.Tensor, choices: torch.Tensor) -> torch.Tensor:
    """Return log(C(count, choices)) without factorial materialization."""
    counts_f = counts.to(torch.float64)
    choices_f = choices.to(torch.float64)
    valid = counts >= choices
    values = (
        torch.lgamma(counts_f + 1)
        - torch.lgamma(choices_f + 1)
        - torch.lgamma(counts_f - choices_f + 1)
    )
    return torch.where(valid, values, torch.full_like(values, -torch.inf))


def select_modal_patches(
    generated_tokens: torch.Tensor,
    n_initial: int,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Select one patch per batch using the CALM combination weighting rule.

    The reference implementation copied every candidate to the CPU, converted
    rows to tuples, counted them with ``collections.Counter`` and looped over
    each batch element. This implementation keeps candidates, counts, weights,
    and sampling on the input device.

    Args:
        generated_tokens: integer tensor shaped ``[batch, samples, patch]``.
        n_initial: reciprocal temperature ``1 / T`` rounded to an integer.
        generator: optional device-compatible generator for reproducibility.
    """
    if generated_tokens.ndim != 3:
        raise ValueError("generated_tokens must have shape [batch, samples, patch]")
    if generated_tokens.numel() == 0 or generated_tokens.shape[1] < 1:
        raise ValueError("at least one candidate per batch is required")
    if n_initial < 1:
        raise ValueError("n_initial must be positive")

    batch_size, sample_count, patch_size = generated_tokens.shape
    device = generated_tokens.device
    batch_ids = (
        torch.arange(batch_size, device=device, dtype=generated_tokens.dtype)
        .view(batch_size, 1, 1)
        .expand(batch_size, sample_count, 1)
    )
    rows = torch.cat((batch_ids, generated_tokens), dim=-1).reshape(-1, patch_size + 1)
    unique_rows, counts = torch.unique(rows, dim=0, return_counts=True)
    unique_batch = unique_rows[:, 0].to(torch.long)

    max_counts = torch.zeros(batch_size, dtype=counts.dtype, device=device)
    max_counts.scatter_reduce_(0, unique_batch, counts, reduce="amax", include_self=False)
    effective_n = torch.minimum(
        max_counts,
        torch.full_like(max_counts, n_initial),
    )
    candidate_n = effective_n[unique_batch]
    log_weights = _log_combinations(counts, candidate_n)

    # Weighted categorical sampling via a per-candidate Gumbel score. Segment
    # argmax is implemented with scatter-reduce, avoiding a batch Python loop.
    uniform = torch.rand(log_weights.shape, device=device, generator=generator, dtype=torch.float64)
    uniform = uniform.clamp_(min=torch.finfo(uniform.dtype).tiny, max=1 - torch.finfo(uniform.dtype).eps)
    scores = log_weights - torch.log(-torch.log(uniform))
    best_scores = torch.full((batch_size,), -torch.inf, dtype=scores.dtype, device=device)
    best_scores.scatter_reduce_(0, unique_batch, scores, reduce="amax", include_self=True)

    candidate_indices = torch.arange(unique_rows.shape[0], device=device, dtype=torch.long)
    winners = scores == best_scores[unique_batch]
    sentinel = torch.full_like(candidate_indices, unique_rows.shape[0])
    winner_indices = torch.full((batch_size,), unique_rows.shape[0], dtype=torch.long, device=device)
    winner_indices.scatter_reduce_(
        0,
        unique_batch,
        torch.where(winners, candidate_indices, sentinel),
        reduce="amin",
        include_self=True,
    )
    if torch.any(winner_indices == unique_rows.shape[0]):
        raise RuntimeError("failed to select a patch for every batch element")
    return unique_rows[winner_indices, 1:].to(generated_tokens.dtype)
