"""Read-only regression tests: original Scheme D, frozen interface and causal masking."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from scripts import office_hybrid_resources as env, office_scheme_d_hybrid_v6 as v6
from scripts.agent_workflow import digest, read_json, write_json, WorkflowError
from scripts.chapter4 import scheme_d_gru_cppo_v1 as study, verify_scheme_d_gru_cppo_v1 as verifier
from scripts.chapter4 import office_dynamics_de as dynamics
from scripts.chapter4.missing import observe, history, TicketGRU, sample_missing
from scripts.benchmark_ticket_routing import CORRECT_DESK


class Chapter4V7ReadOnlyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v6.v5.v4.setup_torch()
        _,_,x,y,_,_=study.inputs()
        cls.frozen=study.load_frozen(study.PAIRS[0],x,y)
        cls.track=study.new_track(140001,10)

    def test_unchanged_environment_and_checkpoint(self):
        ref=read_json(study.ARCH/'environment_check.json');m=dynamics.kernel('D')
        for k in ('states','initial','matrix'): np.testing.assert_array_equal(getattr(m,k),ref['scheme_d_kernel'][k])
        self.assertEqual(env.specification(),ref['resources'])
        for p,h in ref['v6_core_source_hashes'].items(): self.assertEqual(digest(Path(p)),h)
        study.check_frozen(self.frozen)

    def test_exact_inherited_mask_quotas_and_burst_lengths(self):
        for i,scenario in enumerate(study.SCENARIOS):
            mask=sample_missing((100,16),scenario,np.random.default_rng([700,i]))
            self.assertAlmostEqual(mask.mean(),scenario.rate,places=12)
            if scenario.mode=='burst':
                for row in mask:
                    changes=np.diff(np.r_[False,row,False].astype(int));lengths=np.flatnonzero(changes==-1)-np.flatnonzero(changes==1)
                    self.assertTrue(np.all(lengths==scenario.block))

    def test_all_six_zero_mask_methods_bypass_compensation(self):
        f=self.frozen;c=self.track['category'];d=self.track['required'];mask=np.zeros_like(c,dtype=bool);ref=study.reference(f,c,d)
        with patch.object(study,'missing_features',side_effect=AssertionError('0% must not invoke compensation')):
            for obs in study.OBS:
                for method in study.METHODS:
                    got=study.simulate(f,c,d,mask,obs,method,ref)
                    for field in study.FIELDS: np.testing.assert_array_equal(got[field],ref[field])

    def test_hybrid_feature_adapter_is_bitwise_equal(self):
        f=self.frozen;p=study.forward_features(f.agent,f.features,np.arange(5))
        for a,b in zip(p,f.policy,strict=True):np.testing.assert_array_equal(a,b)
        study.check_frozen(f)

    def test_history_does_not_consume_masked_truth_or_future(self):
        v=self.frozen.features[self.track['category'][:2]];mask=np.zeros((2,16),bool);mask[1,4]=True;mask[1,0]=True
        e=np.array([1,1]);t=np.array([0,4]);alt=v.copy();alt[mask]=999;alt[1,5:]=-999;alt[0]=-123
        a,ok=history(observe(v,mask),study.WINDOW,e,t);b,other=history(observe(alt,mask),study.WINDOW,e,t)
        self.assertTrue(torch.equal(a,b));self.assertTrue(torch.equal(ok,other));self.assertFalse(bool(ok[0]))
        model=TicketGRU(v.shape[-1],study.PLAIN,32).eval()
        with torch.no_grad():self.assertTrue(torch.equal(model(a,ok),model(b,other)));self.assertFalse(bool(model(a,ok)[0].any()))

    def test_causal_markov_matches_direct_filter(self):
        c=self.track['category'];mask=sample_missing(c.shape,study.SCENARIOS[3],np.random.default_rng(811))
        np.testing.assert_allclose(study.posterior(c,mask),verifier.independent_posterior(c,mask),rtol=0,atol=1e-12)
        altered=c.copy();altered[mask]=(altered[mask]+1)%5
        np.testing.assert_array_equal(study.posterior(c,mask),study.posterior(altered,mask))

    def test_original_scoring_and_counterfactual_identity(self):
        c=self.track['category'];d=self.track['required'];f=self.frozen
        reference=study.reference(f,c,d);a=reference['action'];u=reference['fraction'];actual=env.process(c,d,a,u)
        for name,val in zip(('budget','routed','complete','reward'),verifier.score(c,d,a,u),strict=True):np.testing.assert_array_equal(getattr(actual,name),val)
        same=env.process(c,d,a,env.DEFAULT_FRACTIONS[a]);other=env.process(c,d,CORRECT_DESK[c],env.DEFAULT_FRACTIONS[CORRECT_DESK[c]])
        np.testing.assert_allclose((actual.reward-same.reward)+(same.reward-other.reward),actual.reward-other.reward,rtol=0,atol=1e-12)
        with self.assertRaises(WorkflowError):verifier.score(c,d,a,np.full_like(u,1.01))

    def test_stage_gate_detects_changed_output(self):
        with TemporaryDirectory(dir='/tmp') as tmp:
            run=Path(tmp);p=run/'stage1';p.mkdir();data=p/'data.txt';data.write_text('baseline\n')
            write_json(p/'verification.json',{'verdict':'PASS','stage':1,'input_version':study.BASE,'subjects':{str(data):digest(data)}})
            study.gate(run,1);data.write_text('changed\n')
            with self.assertRaises(WorkflowError):study.gate(run,1)

if __name__=='__main__':unittest.main()
