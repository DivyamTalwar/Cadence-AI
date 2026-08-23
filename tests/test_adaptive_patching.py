import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class AdaptivePatchingTests(unittest.TestCase):
    def test_entropy_allocates_smaller_patches_to_harder_boundaries(self):
        from models.adaptive_patching import choose_patch_lengths

        entropy = torch.tensor([0.5, 1.5, 2.5, 3.5])
        torch.testing.assert_close(choose_patch_lengths(entropy), torch.tensor([8, 4, 2, 1]))

    def test_refinement_is_budgeted_by_uncertainty_and_patch_width(self):
        from models.adaptive_patching import RefinementAction, RefinementPolicy

        policy = RefinementPolicy()
        actions = policy.decide(torch.tensor([0.1, 0.5, 0.9, 0.9]), torch.tensor([4, 4, 4, 1]))
        expected = torch.tensor(
            [
                int(RefinementAction.ACCEPT),
                int(RefinementAction.RESAMPLE),
                int(RefinementAction.SPLIT),
                int(RefinementAction.RESAMPLE),
            ]
        )
        torch.testing.assert_close(actions, expected)

    def test_consistency_loss_is_zero_for_matching_logits(self):
        from models.adaptive_patching import cross_granularity_consistency_loss

        logits = torch.tensor([[1.0, 2.0, 3.0]])
        loss = cross_granularity_consistency_loss(logits, logits)
        self.assertLess(abs(loss.item()), 1e-6)


if __name__ == "__main__":
    unittest.main()
