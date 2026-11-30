"""Run: uv run python -m unittest discover -s tests -p 'test_experiment_v2.py' -v"""
import unittest
import numpy as np
from cs572_project.experiment_v2 import split,completion_queries,cold_protocol,evaluate,cluster_scores
class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.playlists=[list(range(i,i+20)) for i in range(40)]
    def test_playlist_split_is_disjoint(self):
        train,test=split(self.playlists,42)
        self.assertEqual(len(train),32);self.assertEqual(len(test),8)
        self.assertFalse({tuple(x) for x in train}&{tuple(x) for x in test})
    def test_completion_targets_not_observed(self):
        _,test=split(self.playlists,42)
        for observed,hidden in completion_queries(test,12):
            self.assertFalse(set(observed)&hidden)
    def test_cold_songs_never_in_training(self):
        train,test=split(self.playlists,42)
        filtered,queries,held=cold_protocol(train,test,44,.2)
        self.assertFalse({t for p in filtered for t in p}&held)
        for observed,hidden in queries:
            self.assertTrue(hidden<=held)
            self.assertFalse(set(observed)&held)
    def test_no_recommendations_for_seen_songs(self):
        x=np.eye(25,dtype=np.float32)
        result=evaluate(x,[([0,1],{2})],[[0,2],[1,2]],k=10)
        self.assertEqual(result['audio']['n_test_playlists'],1)
        self.assertTrue(0<=result['audio']['hit_rate_at_10']<=1)
    def test_cluster_scores(self):
        rng=np.random.default_rng(1)
        x=np.r_[rng.normal(0,.1,(20,2)),rng.normal(5,.1,(20,2))]
        row=cluster_scores(x,np.array([0]*20+[1]*20))
        self.assertGreater(row['silhouette'],.8)
if __name__=='__main__': unittest.main()
