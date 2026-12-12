"""Read-only tests for selection, inference boundaries and matched comparisons."""
import unittest
from scripts.chapter4.scheme_d_gru_cppo_v4 import *
class V4Tests(unittest.TestCase):
    def test_receipts(self):
        for d in ('environment','validation','test','analysis'):gate(d)
    def test_no_hidden_or_future(self):
        cats=np.arange(16)[None,:]%5;mask=cats%2==0
        altered=cats.copy();altered[mask]=(cats[mask]+2)%5;altered[:,9:]=(altered[:,9:]+1)%5
        a,b=[v.make_inputs(x,mask,'complete') for x in (cats,altered)]
        for k in vars(a):torch.testing.assert_close(getattr(a,k)[:,:9],getattr(b,k)[:,:9])
    def test_empty_ablation(self):
        _,_,x,y,_,_=v1.inputs()
        m=prev.model_for(PAIRS[0],'partial','D_selected',x,y)
        dim=m.gru.readout.out_features
        out=Empty(m.gru)(torch.ones((2,9,dim+2)),torch.ones(2,dtype=torch.bool))
        self.assertFalse(out.any())
    def test_matching(self):
        for m in CAND:
            prefix='' if m=='V1' else m+'_'
            self.assertEqual(controls(m),[prefix+t for t in ('full','zero','locf')])
    def test_selection(self):
        a=rows(R/'validation/metrics.csv')
        s={m:np.mean([float(t['reward']) for t in a if int(t['index']) and t['method']==m]) for m in CAND}
        self.assertEqual(max(s,key=s.get),read_json(R/'test/selection.json')['selected'])
    def test_recovery(self):
        for r in rows(R/'analysis/seed.csv'):
            d=float(r['denominator'])
            if d<=0:self.assertEqual(r['recovery'],'')
            else:self.assertAlmostEqual(float(r['recovery'])*d,float(r['own_zero_reward']))
