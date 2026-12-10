import unittest

import numpy as np

from cs572_project.evaluate import evaluate


class FinalTests(unittest.TestCase):
    def test_cold_candidates_and_no_mutation(self):
        x = np.random.default_rng(42).normal(size=(30, 4)).astype("float32")
        original = x.copy()
        q = [([0, 1], {29})]
        train = [[0, 1, 2], [1, 3, 4]]
        result = evaluate(x, q, train, 42, 3, candidate_filter={29})
        np.testing.assert_array_equal(x, original)
        self.assertEqual(result["collaborative"]["KNN"]["hit_rate_at_10"], 0)
        self.assertEqual(result["audio"]["GMM"]["hit_rate_at_10"], 1)

    def test_candidate_search_before_truncation(self):
        x = np.ones((250, 3), dtype="float32")
        result = evaluate(x, [([0], {249})], [[0, 1]], candidate_filter={249})
        self.assertEqual(result["audio"]["hit_rate_at_10"], 1)
        result = evaluate(
            x + np.random.default_rng(2).normal(0, 0.001, x.shape),
            [([0], {249})],
            [[0, 1]],
            42,
            3,
            candidate_filter={249},
        )
        self.assertEqual(result["audio"]["KNN"]["hit_rate_at_10"], 1)
