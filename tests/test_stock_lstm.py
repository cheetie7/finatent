import unittest

import torch

from models.screening.stock_lstm import StockLSTM
from models.screening.time_series_encoder import TimeSeriesEncoder
from models.screening.smoke_stock_lstm import diagnose_stock_lstm, run_smoke


class StockLSTMTests(unittest.TestCase):
    def test_structure_shapes_and_raw_prediction(self):
        model = StockLSTM()
        lstm = model.time_series_encoder.lstm
        self.assertTrue(lstm.batch_first)
        self.assertFalse(lstm.bidirectional)
        self.assertEqual((lstm.input_size, lstm.hidden_size, lstm.num_layers), (8, 64, 1))
        for batch in (1, 5, 32):
            inputs = {"stock_sequence": torch.randn(batch, 60, 8),
                      "market_features": torch.randn(batch, 3)}
            report = diagnose_stock_lstm(model, inputs)
            self.assertEqual(report["lstm_hidden_shape"], [batch, 64])
            self.assertEqual(report["market_representation_shape"], [batch, 8])
            self.assertEqual(report["fusion_shape"], [batch, 72])
            self.assertEqual(report["output_shape"], [batch, 1])
            self.assertEqual(sum(report["component_parameters"].values()), report["total_parameters"])
            self.assertTrue(report["predictions_finite"])
        with torch.no_grad():
            model.regression_head[-1].weight.zero_()
            model.regression_head[-1].bias.fill_(-3)
        self.assertEqual(model(torch.zeros(1, 60, 8), torch.zeros(1, 3)).item(), -3)

    def test_encoder_uses_final_unidirectional_hidden_state(self):
        encoder = TimeSeriesEncoder()
        sequence = torch.randn(4, 60, 8)
        outputs, (hidden, _) = encoder.lstm(sequence)
        torch.testing.assert_close(encoder(sequence), hidden[-1])
        torch.testing.assert_close(encoder(sequence), outputs[:, -1])
        # Splitting a chronological sequence and carrying state must match full encoding.
        _, state = encoder.lstm(sequence[:, :30])
        _, (tail, _) = encoder.lstm(sequence[:, 30:], state)
        torch.testing.assert_close(encoder(sequence), tail[-1])

    def test_configurable_sizes(self):
        model = StockLSTM(input_size=4, hidden_size=12, window_length=10,
                          market_dim=2, market_hidden_dim=5, head_hidden_dim=7, dropout=.1)
        self.assertEqual(model(torch.randn(3, 10, 4), torch.randn(3, 2)).shape, (3, 1))

    def test_invalid_inputs_are_rejected(self):
        model = StockLSTM()
        for sequence, market in (
            (torch.ones(3, 59, 8), torch.ones(3, 3)),
            (torch.ones(3, 60, 7), torch.ones(3, 3)),
            (torch.ones(3, 60, 8), torch.ones(2, 3)),
            (torch.full((3, 60, 8), float("nan")), torch.ones(3, 3)),
            (torch.ones(3, 60, 8), torch.full((3, 3), float("inf"))),
        ):
            with self.assertRaises(ValueError):
                model(sequence, market)

    def test_diagnostics_restore_modes_and_remove_hooks(self):
        model = StockLSTM()
        model.market_encoder.eval()
        modes = [m.training for m in model.modules()]
        inputs = {"stock_sequence": torch.randn(2, 60, 8),
                  "market_features": torch.randn(2, 3)}
        state = torch.get_rng_state()
        diagnose_stock_lstm(model, inputs)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(modes, [m.training for m in model.modules()])
        self.assertFalse(model.time_series_encoder._forward_hooks)
        self.assertFalse(model.regression_head._forward_pre_hooks)

    def test_real_train_batch_is_reproducible_and_updates_every_component(self):
        a, b = run_smoke(), run_smoke()
        self.assertEqual(a, b)
        self.assertEqual(a["split"], "train")
        self.assertEqual(a["output_shape"], a["loss_target_shape"])
        self.assertTrue(all(a["components_updated"].values()))
        self.assertTrue(a["post_update_predictions_finite"])
        for step in a["gradient_norms"]:
            self.assertTrue(all(value > 0 for value in step.values()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable on this machine")
    def test_cuda_forward_and_backward(self):
        model = StockLSTM().cuda()
        output = model(torch.randn(2, 60, 8, device="cuda"),
                       torch.randn(2, 3, device="cuda"))
        output.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
