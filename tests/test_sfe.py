"""CPU checks. No dataset or saved weights required."""
import unittest

import torch

from evaluate import sensitivity_hook
from sfe_variants import matched_selection
from train import build_model


class SFETest(unittest.TestCase):
    def test_frequency_selection(self):
        mask = matched_selection(80, 80).squeeze().bool()
        freq = torch.fft.fftfreq(80)
        radial = (freq[:, None].square() + freq.square()).sqrt() > 0.3
        self.assertEqual(int(mask.sum()), int(radial.sum()))
        self.assertFalse(torch.equal(mask, radial))
        rev = (-torch.arange(80)) % 80
        self.assertTrue(torch.equal(mask, mask[rev][:, rev]))

    @torch.inference_mode()
    def test_decoder_and_sensitivity(self):
        net = build_model("full", 10).eval()
        hook = sensitivity_hook(net, "angle")
        try:
            pred = net(torch.zeros(1, 3, 160, 160))[0]
            self.assertEqual(pred.shape, (1, 300, 14))
            self.assertTrue(torch.isfinite(pred).all())
        finally:
            hook.remove()

    def test_ablation_structure(self):
        for name in ("s5-a", "s5-b", "s5-c", "s5-d", "s6-a", "s6-b", "s6-c", "s6-d"):
            with self.subTest(variant=name):
                self.assertEqual(build_model(name, 10).sfe_variant, name)


if __name__ == "__main__":
    unittest.main()
