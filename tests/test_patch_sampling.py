import unittest

try:
    import torch
except ImportError:  # source-only CI can still run provenance tests
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class PatchSamplingTests(unittest.TestCase):
    def test_selects_only_candidate_meeting_highest_multiplicity(self):
        from models.patch_sampling import select_modal_patches

        candidates = torch.tensor([[[1, 2], [1, 2], [1, 2], [9, 9]]])
        selected = select_modal_patches(candidates, n_initial=2)
        torch.testing.assert_close(selected, torch.tensor([[1, 2]]))

    def test_batches_are_counted_independently(self):
        from models.patch_sampling import select_modal_patches

        candidates = torch.tensor(
            [
                [[1, 1], [1, 1], [2, 2]],
                [[8, 8], [9, 9], [9, 9]],
            ]
        )
        selected = select_modal_patches(candidates, n_initial=2)
        torch.testing.assert_close(selected, torch.tensor([[1, 1], [9, 9]]))

    def test_rejects_invalid_shapes(self):
        from models.patch_sampling import select_modal_patches

        with self.assertRaises(ValueError):
            select_modal_patches(torch.tensor([1, 2, 3]), n_initial=2)


if __name__ == "__main__":
    unittest.main()
