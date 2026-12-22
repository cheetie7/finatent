import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from data.commodity.preprocessing import TrainOnlyScaler


class TrainOnlyScalerTests(unittest.TestCase):
    def test_fit_ignores_validation_and_test_and_preserves_mask(self):
        frame = pd.DataFrame({"trade_date": ["2023-12-28", "2023-12-29",
                                             "2024-01-02", "2025-01-02"],
                              "factor": [1.0, 3.0, 1000.0, np.nan]})
        scaler = TrainOnlyScaler.fit(frame, ["factor"], "2020-01-01", "2023-12-31")
        self.assertAlmostEqual(scaler.mean[0], 2.0)
        self.assertAlmostEqual(scaler.scale[0], 1.0)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "scaler.json"
            scaler.save(path)
            loaded = TrainOnlyScaler.load(path)
            result, mask = loaded.transform(np.array([[1000.0], [0.0]], dtype=np.float32),
                                            np.array([[True], [False]]))
            self.assertAlmostEqual(float(result[0, 0]), 998.0)
            self.assertEqual(float(result[1, 0]), 0.0)
            self.assertEqual(mask[:, 0].tolist(), [True, False])


if __name__ == "__main__":
    unittest.main()
