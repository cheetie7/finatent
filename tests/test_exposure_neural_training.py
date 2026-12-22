"""Training-only checks: this test module never loads the 2025 target table."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from data.commodity.exposure_neural_dataset import ExposureNeuralData, HIERARCHICAL
from models.commodity.exposure_neural_experiment import selected_epochs
from models.commodity.exposure_neural_trainer import hierarchical_predictions, rank_metrics


class NeuralTrainingTests(unittest.TestCase):
    def test_validation_scope_and_frozen_evaluation_reproduction(self):
        with patch('data.commodity.exposure_neural_dataset.load_test', side_effect=AssertionError('2025 target read')):
            data = ExposureNeuralData(include_test=False)
        self.assertEqual(data.panel.safe_split.value_counts().to_dict(),{'train':31720,'validation':8871})
        with self.assertRaises(ValueError):
            data.dataset('test')
        frame = data.dataset('validation').samples_frame
        old = pd.read_csv(HIERARCHICAL/'ranked_predictions.csv',
                          usecols=['stock_id','prediction_date','M1_score','M6_score'],
                          parse_dates=['prediction_date'],float_precision='round_trip')
        old = old[old.prediction_date.dt.year.eq(2024)]
        frame = frame.merge(old,on=['stock_id','prediction_date'],validate='one_to_one')
        predicted = hierarchical_predictions(frame,frame.M1_score)
        np.testing.assert_array_equal(predicted.hierarchical_score,predicted.M6_score)
        metrics = rank_metrics(predicted)
        baseline = pd.read_csv(HIERARCHICAL/'overall_metrics.csv').query("year==2024 and sampling=='overlapping'").set_index('model')
        for prefix, model in [('raw','M1'),('hierarchical','M6')]:
            for column in ['Mean_RankIC','RankICIR','RankIC_positive_rate','Top5','Top10',
                           'Top5_excess','Top10_excess','Top5_win_rate','Top10_win_rate']:
                self.assertAlmostEqual(metrics[f'{prefix}_{column}'],baseline.loc[model,column],places=12)

    def test_selection_uses_earliest_exact_ties_and_ignores_topk(self):
        history = pd.DataFrame({'epoch':[3,1,2,4], 'hierarchical_Mean_RankIC':[.3,.3,.1,.1],
                                'raw_Mean_RankIC':[.1,.1,.2,.2],'Validation_MSE':[.2,.3,.2,.2],
                                'hierarchical_Top5_excess':[0.,0.,0.,1000.]})
        self.assertEqual(selected_epochs(history),{'best_hierarchical_rankic':1,'best_raw_rankic':2,'best_mse':2,'last':4})


if __name__=='__main__':
    unittest.main()
