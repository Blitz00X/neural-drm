from unittest import TestCase,main
import numpy as np
from geometry import PublicMap, warp, heights, value_jac, GRID
from experiment import make_data, signature, prefix, merge, make_model, val_mse, target, coords
from source.keyed_world import _key_params, _value_noise

class Pilot(TestCase):
    def test_public_map_matches_original(self):
        for s in [1003,402,101]:
            x = np.random.default_rng(s).uniform(0,1,(400,2))
            model=PublicMap()
            model.p=_key_params(s)
            _,h,b=target(x,s)
            hp,bp=model.predict(x)
            np.testing.assert_allclose(h,hp,rtol=0,atol=1e-13)
            np.testing.assert_array_equal(b,bp)
            np.testing.assert_allclose(heights(*warp(x,model.p)),h,rtol=0,atol=1e-13)

    def test_derivative(self):
        x=np.random.default_rng(77).uniform(0,1,(300,2))
        for p in GRID[:4]:
            _,jac=value_jac(x,p)
            approx = np.column_stack([(heights(*warp(x,p+d))-heights(*warp(x,p-d)))/(2e-7)
                                      for d in np.eye(4)*1e-7])
            np.testing.assert_allclose(jac,approx,atol=1e-7,rtol=1e-7)

    def test_paired_layout(self):
        for seed in range(4):
            cur,a,t=make_data(seed)
            same,b,u=make_data(seed,'local')
            self.assertEqual(signature(cur,*t.values()),signature(same,*u.values()))
            for pair in (a,b):
                for x,y in zip(pair['fixed'],pair['rotated']):
                    np.testing.assert_array_equal(x[0],y[0])
                    self.assertFalse(np.allclose(x[1],y[1]))
                    self.assertEqual(len(merge(cur,*pair['fixed'])[0]),300)
            self.assertEqual(len({tuple(np.floor(v[0][0]*2)) for v in t.values()}),4)
            np.testing.assert_array_equal(coords(seed,'A',1,10),prefix(cur,10)[0])
            for r,part in zip('BC',a['fixed']):
                self.assertTrue(np.array_equal(np.floor(2*part[0][0]),np.floor(2*t[r][0][0])))
            for part in b['fixed']:
                self.assertTrue(np.array_equal(np.floor(2*part[0][0]),np.floor(2*cur[0][0])))

    def test_no_test_labels_to_fit(self):
        from unittest.mock import patch
        import experiment
        cur,h,t=make_data(111)
        with patch('experiment.make_data',side_effect=lambda seed,layout='cross':make_data(seed,layout)):
            normal=experiment.transfer(111,'matern')
        def perturb(seed,layout='cross'):
            cur,h,test=make_data(seed,layout)
            return cur,h,{r:(x,1-y,(b+1)%4) for r,(x,y,b) in test.items()}
        with patch('experiment.make_data',side_effect=perturb):
            changed=experiment.transfer(111,'matern')
        for a,b in zip(normal,changed):
            self.assertEqual(a['val_mse'],b['val_mse'])
            self.assertEqual(a['use_history'],b['use_history'])
            self.assertEqual(a['train_id'],b['train_id'])
        self.assertNotEqual(normal[0]['rmse'],changed[0]['rmse'])

if __name__=='__main__':main()
