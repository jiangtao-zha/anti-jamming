"""Read-only integrity and causal regression tests."""
import unittest
from scripts.chapter4.scheme_d_gru_cppo_v3 import *

class V3Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v6.v5.v4.setup_torch()
    def test_seals(self):
        for i in range(1,5):gate(i)
    def test_no_future_or_hidden_codes(self):
        a=np.arange(16).reshape(1,16)%5;mask=a%2==0
        b=a.copy();b[mask]=(b[mask]+2)%5;b[:,10:]=(b[:,10:]+1)%5
        x,y=[make_inputs(z,mask,'complete') for z in (a,b)]
        for k in vars(x):torch.testing.assert_close(getattr(x,k)[:,:10],getattr(y,k)[:,:10])
    def test_full_and_history_isolation(self):
        a=np.zeros((2,16),int);mask=np.zeros_like(a,bool);mask[1,:]=True
        for obs in OBS:
            x=make_inputs(a,mask,obs)
            self.assertFalse(x.available[1].any())
            self.assertFalse(x.signal[1].any())
            self.assertEqual(bool(x.labels[1].any()),obs=='partial')
    def test_paired_fresh_starts(self):
        _,_,x,y,_,_=v1.inputs()
        fp=[fingerprints(initial_model(PAIRS[0],'partial',m,x,y)) for m in MODES]
        self.assertEqual(fp[0],fp[1]);self.assertEqual(fp[0],fp[2])
        self.assertEqual(fp[0]['gru'],fp[3]['gru'])
        self.assertEqual(fp[3]['feature'],fp[4]['feature'])
    def test_freeze_and_selection(self):
        for seed,path in PAIRS:
            for obs in OBS:
                b=read_json(fit_dir(R/'stage2',seed,obs,'B')/'receipt.json')
                self.assertTrue(b['base_pass'])
                self.assertEqual(b['stages'][1]['allowed'],['gru'])
                for mode in MODES:
                    d=fit_dir(R/'stage2',seed,obs,mode)
                    r=read_json(d/'receipt.json')
                    self.assertEqual(r['selected_update'],int(max(rows(d/'validation.csv'),key=lambda x:float(x['nonzero_reward']))['update']))
                    self.assertEqual(r['supervised_samples'],86400 if mode=='C' else 0)
