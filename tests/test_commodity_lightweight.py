import json
from pathlib import Path
import tempfile
import unittest

import torch

from models.commodity.final_frozen_test import ROOT
from models.commodity.lightweight_model import (FundamentalGRU, LightweightTrainer,
                                                create_lightweight_model, lightweight_config)
from models.commodity.model import create_model, parameter_count
from models.commodity.round1 import loaders


class LightweightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        frozen = json.loads((ROOT / 'frozen_model_config.json').read_text())
        cls.specs = {row['commodity']: row['final'] for row in frozen['models']}

    def test_real_batches_and_checkpoint(self):
        for c in ('copper', 'crude_sc'):
            with self.subTest(commodity=c), tempfile.TemporaryDirectory() as directory:
                spec = self.specs[c]
                config = lightweight_config(spec['config'], directory)
                config['training']['device'] = 'cpu'
                name = spec['model_name']
                train, validation = loaders(config, c)
                batch = next(iter(validation))
                trainer = LightweightTrainer(config, c, name, directory)
                model = trainer.model
                self.assertIsInstance(model.encoders['fundamental'], FundamentalGRU)
                self.assertEqual(model.branches, tuple(spec['config']['models'][name]))
                widths = {'stock': 16, 'factor': 8, 'fundamental': 8, 'commodity': 4}
                embeddings = model.encode(batch)
                self.assertEqual({k: v.shape[1] for k, v in embeddings.items()}, {k: widths[k] for k in model.branches})
                self.assertEqual(model.embedding_size, 32 if c == 'copper' else 36)
                self.assertEqual(model.head[0].in_features, model.embedding_size)
                self.assertEqual(parameter_count(model), 2881 if c == 'copper' else 3105)
                self.assertLess(parameter_count(model), parameter_count(create_model(spec['config'], name)))
                self.assertEqual({id(p) for p in model.parameters()}, {id(p) for group in trainer.optimizer.param_groups for p in group['params']})
                model.train()
                y = model(batch)
                self.assertEqual(y.shape, (len(batch['ticker']), 1))
                loss = torch.nn.functional.mse_loss(y[:, 0], batch['target_return'])
                loss.backward()
                self.assertTrue(torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
                model.eval()
                changed = {k: v.clone() for k, v in batch.items() if isinstance(v, torch.Tensor)}
                for branch in model.branches:
                    changed[f'{branch}_mask'][0] = False
                    changed[f'{branch}_x'][0] = float('nan')
                masked = model(changed)
                for branch in model.branches:
                    changed[f'{branch}_x'][0] = 1e10
                torch.testing.assert_close(masked, model(changed), rtol=0, atol=0)
                self.assertTrue(torch.isfinite(masked).all())
                checkpoint = Path(directory) / 'smoke.pt'
                torch.save(model.state_dict(), checkpoint)
                restored = create_lightweight_model(config, name).eval()
                restored.load_state_dict(torch.load(checkpoint, weights_only=True))
                torch.testing.assert_close(model(batch), restored(batch), rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
