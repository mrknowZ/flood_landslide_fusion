import unittest
import numpy as np

from src.training.swat_adjustment import adjusted, water_weight, paired_blocks
from src.training.swat_conditional import block_counts
from src.training.swat_weather_alignment import align


class RevisionChecks(unittest.TestCase):
    def test_consensus_and_weight(self):
        hist = np.zeros((1,3,8))
        hist[0,1,0] = 100
        hist[0,2,3] = 1500
        w = water_weight(hist)
        self.assertEqual(w[0,0],2)
        self.assertEqual(w[0,1],.5)
        self.assertLess(w[0,2],1.01)
        c = np.array([.01,.04,0])
        z = adjusted(c,np.ones(3),{300:w[0]})
        np.testing.assert_allclose(z['consensus'],[.1,.2,0])
        np.testing.assert_allclose(z['adjusted_300'],[.2,.1,0])

    def test_paired_identical(self):
        y = np.array([[1,0,1,0],[1,0,0,0]])
        valid = np.ones_like(y,dtype=bool)
        self.assertEqual(block_counts(valid,y,2),(2,2))
        r = paired_blocks(y,y,y,valid,2,np.random.default_rng(7),repeats=10)
        self.assertEqual(r['usable'],10)
        self.assertEqual(r['p025'],0)
        self.assertEqual(r['p975'],0)

    def test_alignment_uses_no_reference_or_other_channels(self):
        x = np.random.default_rng(22).normal(size=(5,7,25))
        target = 4*x+16
        target[...,11] = 1
        out = align(x,target)
        np.testing.assert_allclose(out[...,11],x[...,11].mean())
        np.testing.assert_allclose(out[...,12:16],x[...,12:16],atol=1e-6)
        np.testing.assert_array_equal(out[...,:11],target[...,:11])
        np.testing.assert_array_equal(out[...,16:],target[...,16:])
        target[0,0,12]=np.nan
        with self.assertRaises(ValueError):
            align(x,target)
