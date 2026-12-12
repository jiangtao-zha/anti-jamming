"""V2 office-only read-only / backward-without-step regression tests."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from scripts.agent_workflow import digest,read_json,write_json,WorkflowError
from scripts import office_hybrid_resources as env, office_scheme_d_hybrid_v6 as v6
from scripts.chapter4 import scheme_d_gru_cppo_v2 as s, scheme_d_gru_cppo_v1 as v1, verify_scheme_d_gru_cppo_v1 as oldverify
from scripts.chapter4.missing import observe,history

RUN=Path('results/workflow/chapter4-scheme-d-gru-cppo-v2')

class V2ReadOnlyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v6.v5.v4.setup_torch();_,_,cls.signals,cls.labels,_,_=v1.inputs();cls.data=v1.arrays(RUN/'stage2/trajectories_and_masks.npz')
        cls.pair=s.PAIRS[0];cls.cats,cls.req,cls.done,cls.mask=s.train_arrays(cls.data,cls.pair[1]);cls.sched=v1.arrays(RUN/'stage2/schedules/seed-42.npz')

    def model(self,mode='A',obs='complete'):return s.initial_model(self.pair,obs,mode,self.signals,self.labels)

    def test_environment_sources_unchanged(self):
        cfg=read_json(s.OLD/'stage1/environment_check.json');self.assertEqual(len(cfg['core_source_sha256']),18)
        for p,h in cfg['core_source_sha256'].items():self.assertEqual(digest(Path(p)),h)
        self.assertEqual(env.specification(),cfg['resources'])

    def test_same_initial_tensors_scopes_and_frozen_buffers(self):
        ref=s.fingerprints(self.model())
        for mode in s.MODES:
            m=self.model(mode);self.assertEqual(s.fingerprints(m),ref);self.assertEqual(s.verify_scope(m,ref),ref)
            for k,g in m.groups().items():self.assertEqual(all(p.requires_grad for p in g.parameters()),k in s.ALLOW[mode])

    def test_history_interface_and_no_hidden_features(self):
        m=self.model('C');ep=self.sched['order'][0];c=self.cats[ep];mask=self.mask[ep];b=s.make_inputs(c,mask,'complete').take(np.arange(len(ep)))
        with torch.no_grad():
            table=m.feature_table();x=b.history[b.missing];restored=torch.cat((x[...,:5]@table,x[...,5:]),dim=-1)
            e,t=np.nonzero(mask);old,has=history(observe(table.numpy()[c],mask),v1.WINDOW,e,t);torch.testing.assert_close(restored,old,rtol=0,atol=0);torch.testing.assert_close(b.available[b.missing],has,rtol=0,atol=0)
        changed=c.copy();changed[mask]=(changed[mask]+1)%5
        other=s.make_inputs(changed,mask,'complete').take(np.arange(len(ep)))
        for x,y in zip(vars(b).values(),vars(other).values(),strict=True):torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_future_frames_do_not_change_current_query(self):
        m=self.model('C');c=self.cats[:4].copy();mask=np.zeros_like(c,dtype=bool);mask[1,4]=True;alt=c.copy();alt[1,4:]=(alt[1,4:]+1)%5;alt[0]=(alt[0]+1)%5
        a=s.make_inputs(c,mask,'complete').take(np.arange(4));b=s.make_inputs(alt,mask,'complete').take(np.arange(4));ix=16+4
        torch.testing.assert_close(a.history[ix],b.history[ix],rtol=0,atol=0)
        with torch.no_grad():d,n,v=m.forward(a);e,q,w=m.forward(b);torch.testing.assert_close(d.probs[ix],e.probs[ix],rtol=0,atol=0);torch.testing.assert_close(n.loc[ix],q.loc[ix],rtol=0,atol=0)

    def test_common_rollout_exact_reward_and_gradient_scopes(self):
        ep=self.sched['order'][0];c=self.cats[ep].ravel();req=self.req[ep].ravel();b=s.make_inputs(self.cats[ep],self.mask[ep],'complete').take(np.arange(len(ep)));ref=None
        for mode in s.MODES:
            m=self.model(mode);initial=s.fingerprints(m);raw,act,out=s.rollout(m,b,c,req,self.sched['draw'][0],self.sched['noise'][0]);np.testing.assert_array_equal(raw['reward'],oldverify.score(c,req,raw['action'],raw['fraction'])[-1])
            if ref is None:ref=raw
            else:
                for k in s.RAW_FIELDS:np.testing.assert_array_equal(raw[k],ref[k])
            adv,ret=s.returns_for(m,act,out.reward,self.done[ep].ravel());loss,*_=s.loss_for(m,b,act,adv,ret);loss.backward();g=dict(zip(s.GROUPS,s.gradients(m),strict=True));self.assertGreater(g['gru'],0)
            for k in s.GROUPS:
                if k not in s.ALLOW[mode]:self.assertEqual(g[k],0)
            if mode=='C':self.assertGreater(g['feature'],0);self.assertGreater(g['critic'],0)
            self.assertEqual(s.verify_scope(m,initial),initial)

    def test_schedule_and_exact_episode_budget(self):
        self.assertEqual((s.ROLLOUTS,s.BATCH,s.PPO_EPOCHS),(400,256,3));gen=s.schedule(self.pair)
        for k,v in gen.items():np.testing.assert_array_equal(v,self.sched[k])
        for rows in gen['order'].reshape(4,1600):np.testing.assert_array_equal(np.sort(rows),np.arange(1600))

    def test_selected_and_final_overlay(self):
        p=s.fit_dir(RUN/'stage2',42,'complete','C');receipt=read_json(p/'receipt.json')
        for tag in ('selected','final'):
            m,meta=s.reload_model(p/f'{tag}.pt',self.pair,'complete','C',self.signals,self.labels)
            self.assertEqual(digest(p/f'{tag}.pt'),receipt[tag+'_sha256']);self.assertEqual(s.fingerprints(m),meta['fingerprints'])

    def test_norm_roundoff_repair_bounded_and_raw_unmodified(self):
        audit=read_json(RUN/'logs/norm_reduction_audit.json');fix=read_json(RUN/'logs/norm_reduction_repair.json')
        self.assertGreater(sum(x['failed_old_tolerance'] for x in audit['records']),0)
        self.assertLess(audit['relative_max'],fix['new_rtol']);self.assertEqual(fix['new_rtol'],128*np.finfo(np.float32).eps)
        for x in audit['records']:self.assertEqual(digest(Path(x['file'])),x['sha256'])
        with self.assertRaises(AssertionError):np.testing.assert_allclose([1.1],[1.0],atol=fix['new_atol'],rtol=fix['new_rtol'])

    def test_gate_rejects_tampering(self):
        with TemporaryDirectory(dir='/tmp') as temp:
            root=Path(temp);p=root/'stage1';p.mkdir();x=p/'a.txt';x.write_text('valid');write_json(p/'verification.json',{'verdict':'PASS','stage':1,'input_version':s.BASE,'subjects':{str(x):digest(x)}});s.gate(root,1);x.write_text('changed')
            with self.assertRaises(WorkflowError):s.gate(root,1)

if __name__=='__main__':unittest.main()
