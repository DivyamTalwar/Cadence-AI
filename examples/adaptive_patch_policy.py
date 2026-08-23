"""Inspect Cadence's entropy-driven patch/refinement decisions."""

import torch

from models.adaptive_patching import RefinementPolicy, choose_patch_lengths


entropy = torch.tensor([0.7, 1.4, 2.8, 3.4])
uncertainty = torch.tensor([0.1, 0.4, 0.8, 0.9])
lengths = choose_patch_lengths(entropy)
actions = RefinementPolicy().decide(uncertainty, lengths)
print({"entropy": entropy.tolist(), "patch_lengths": lengths.tolist(), "actions": actions.tolist()})
