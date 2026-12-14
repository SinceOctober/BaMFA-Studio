import unittest
import numpy as np
import xarray as xr
from core.result_view import interval_overview
from core.results._compat import build_inference_data

class IntervalTests(unittest.TestCase):
    def data(self):
        # 20 deliberately skewed draws: mean may be outside the shortest interval.
        a=np.array([1.]*19+[1000.]); b=np.arange(20.)-10
        values=np.stack([a,b],axis=-1).reshape(2,10,2)
        return build_inference_data({'posterior':xr.Dataset({'theta':(('chain','draw','variable_id'),values)},coords={'variable_id':['F','S']})})

    def test_shortest_interval_and_signed_values(self):
        r=interval_overview(self.data(),['F','S'],['S','F'],.9)
        self.assertEqual(list(r.variable_id),['S','F'])
        self.assertEqual(float(r.iloc[0].lower),-10.)
        self.assertEqual(float(r.iloc[0].upper),8.)
        self.assertEqual(float(r.iloc[1].lower),1.)
        self.assertEqual(float(r.iloc[1].upper),1.)
        self.assertGreater(float(r.iloc[1]['mean']),float(r.iloc[1].upper))

    def test_bad_selection(self):
        for chosen in ([],['F','F'],['missing']):
            with self.assertRaises(ValueError): interval_overview(self.data(),['F','S'],chosen)
