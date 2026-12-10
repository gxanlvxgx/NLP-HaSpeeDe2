import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from compare_preprocessing_bootstrap import macro_f1_samples
from paired_bootstrap import bootstrap_macro_f1

class PreprocessingBootstrapTests(unittest.TestCase):
    def test_vectorized_macro_f1_matches_reference_including_missing_classes(self):
        y = np.array([0, 0, 1, 1], dtype=np.int8)
        predictions = [np.array([0, 1, 1, 0]), np.array([0, 0, 1, 1]), np.zeros(4, dtype=int)]
        indices = np.array([[0,1,2,3], [0,0,1,1], [2,2,3,3], [0,0,2,2]])
        np.testing.assert_allclose(macro_f1_samples(y, predictions, indices), bootstrap_macro_f1(y, predictions, indices))
