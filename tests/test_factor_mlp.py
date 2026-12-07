import unittest

import torch
from torch import nn

from models.screening.diagnostics import diagnose_model
from models.screening.factor_mlp import FactorMLP
from models.screening.smoke_factor_mlp import run_smoke


class FactorMLPTests(unittest.TestCase):
    def test_architecture_shapes_and_raw_output(self):
        model = FactorMLP()
        self.assertEqual([(m.in_features, m.out_features) for m in model.modules()
                          if isinstance(m, nn.Linear)], [(20, 64), (64, 32), (3, 8), (40, 32), (32, 1)])
        for batch in (1, 7, 32):
            self.assertEqual(model(torch.randn(batch, 20), torch.randn(batch, 3)).shape, (batch, 1))
        with torch.no_grad():
            model.regression_head[-1].weight.zero_()
            model.regression_head[-1].bias.fill_(-2)
        self.assertTrue(model(torch.zeros(1, 20), torch.zeros(1, 3)).eq(-2).all())

    def test_configurable_dimensions(self):
        model = FactorMLP(factor_dim=6, market_dim=2, factor_hidden_dims=(16, 5),
                          market_hidden_dim=4, head_hidden_dim=7, dropout=0.1)
        self.assertEqual(model(torch.randn(3, 6), torch.randn(3, 2)).shape, (3, 1))

    def test_bad_inputs_fail_explicitly(self):
        model = FactorMLP()
        for factors, market in ((torch.ones(3, 19), torch.ones(3, 3)),
                                (torch.ones(3, 20), torch.ones(2, 3)),
                                (torch.full((3, 20), float("nan")), torch.ones(3, 3)),
                                (torch.ones(3, 20), torch.full((3, 3), float("inf")))):
            with self.assertRaises(ValueError):
                model(factors, market)

    def test_diagnostics_preserve_mode_and_count_frozen_parameters(self):
        model = FactorMLP()
        model.factor_encoder.eval()
        modes = [module.training for module in model.modules()]
        model.market_encoder[0].weight.requires_grad_(False)
        inputs = {"quant_factors": torch.ones(4, 20), "market_features": torch.ones(4, 3)}
        state = torch.get_rng_state()
        info = diagnose_model(model, inputs)
        self.assertEqual(info["total_parameters"], sum(p.numel() for p in model.parameters()))
        self.assertEqual(info["total_parameters"] - info["trainable_parameters"], 24)
        self.assertEqual(info["output_shape"], [4, 1])
        self.assertTrue(info["predictions_finite"])
        self.assertEqual(modes, [module.training for module in model.modules()])
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_real_train_batch_smoke_is_reproducible(self):
        first, second = run_smoke(), run_smoke()
        self.assertEqual(first, second)
        self.assertEqual(first["output_shape"], [32, 1])
        self.assertEqual(first["loss_target_shape"], [32, 1])
        self.assertEqual(first["split"], "train")
        self.assertTrue(first["parameters_updated"])
        self.assertTrue(first["post_update_predictions_finite"])
        self.assertTrue(all(norm > 0 for norm in first["gradient_norms"]))


if __name__ == "__main__":
    unittest.main()
