from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class SourceInvariantTests(unittest.TestCase):
    def test_all_heads_initialize_sample_count(self):
        for filename in ("modeling_energy.py", "modeling_diffusion.py", "modeling_flow.py"):
            source = (ROOT / "models" / filename).read_text()
            self.assertIn("self.num_samples = config.num_samples", source, filename)

    def test_diffusion_noise_uses_conditioning_device(self):
        source = (ROOT / "models" / "modeling_diffusion.py").read_text()
        self.assertNotIn(".cuda()", source)
        self.assertIn("device=z.device", source)

    def test_data_directory_is_consistent(self):
        source = (ROOT / "data" / "get_data.sh").read_text()
        self.assertIn("cd pile-uncopyrighted/train", source)
        self.assertNotIn("pile_uncopyrighted", source)


if __name__ == "__main__":
    unittest.main()
