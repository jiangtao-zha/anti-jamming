"""Separate programmatic verification of the office-only V2 study (single Agent)."""
import argparse
import csv
import hashlib
from pathlib import Path
import subprocess
import time
from collections import defaultdict

import numpy as np
import torch

from scripts import office_hybrid_resources as env, office_scheme_d_hybrid_v6 as v6
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.benchmark_ticket_routing import LENGTH, TICKETS, CORRECT_DESK
from scripts.audit_chapter3_synthetic_actions import squash_unit
from scripts.chapter4 import scheme_d_gru_cppo_v1 as v1, verify_scheme_d_gru_cppo_v1 as oldverify
from scripts.chapter4 import scheme_d_gru_cppo_v2 as s
from scripts.chapter4 import office_dynamics_de as dynamics
from scripts.chapter4.missing import sample_missing, observe, history


def close(got,want,atol=1e-12,rtol=0):np.testing.assert_allclose(got,want,atol=atol,rtol=rtol)


def verify1(folder):
    d=folder/'stage1';cfg=read_json(d/'config.json');prior=read_json(s.OLD/'scientific_acceptance.json')
    require(prior['verdict']=='PASS' and read_json(folder/'v1_replay.json')['verdict']=='PASS','V1 replay missing')
    # V1 root documents have been archived by their original Git commit; all other signed input artifacts remain unchanged.
    for name,sha in prior['subjects'].items():
        if name in ('TASK.md','PLAN.md','RESULT.md','LESSONS.md','FEEDBACK.json'):
            actual=hashlib.sha256(subprocess.check_output(['git','show',f'{s.BASE}:{name}'])).hexdigest()
        else:actual=digest(Path(name))
        require(actual==sha,'V1 signed input changed: '+name)
    require(cfg==read_json(d/'config.json') and cfg['task_sha256']==digest(Path('TASK.md')) and cfg['plan_sha256']==digest(Path('PLAN.md')),'Task/plan not bound')
    require(cfg['rollouts']==400 and cfg['adam_steps_per_fit']==1200 and cfg['batch']==256 and cfg['modes']=={k:list(v) for k,v in s.ALLOW.items()},'Training budget/scope incorrect')
    core=read_json(s.OLD/'stage1'/'environment_check.json');report=read_json(d/'environment_check.json')
    require(report['core_source_sha256']==core['core_source_sha256'] and len(core['core_source_sha256'])==18,'Core list differs')
    for p,h in core['core_source_sha256'].items():require(digest(Path(p))==h,'Environment source changed')
    model=dynamics.kernel('D')
    for k in ('states','matrix','initial'):np.testing.assert_array_equal(getattr(model,k),core['kernel'][k])
    require(env.specification()==core['resources']==report['resources'],'Resources changed')
    _,_,signals,labels,_,_=v1.inputs();records={(r['seed'],r['observation']):r for r in read_json(d/'initial_fingerprints.json')}
    require(len(records)==10,'Initial model coverage wrong')
    data=v1.arrays(s.OLD/'stage2'/'trajectories_and_masks.npz');cats,demand,_,masks=v1.test_bank(data)
    for pair in s.PAIRS:
        for obs in s.OBS:
            m=s.initial_model(pair,obs,'A',signals,labels);rec=records[pair[0],obs];require(m.source==rec['source'] and s.fingerprints(m)==rec['initial'],'Initial weights mismatched')
            f=s.view(m);c=cats[-16:];req=demand[-16:];ref=v1.reference(f,c,req)
            for i in (0,3,8,14):
                mask=masks[i,-16:];x=s.make_inputs(c,mask,obs);b=x.take(np.arange(len(c)))
                with torch.no_grad():
                    d0,n,_=m.forward(b);a=d0.probs.argmax(-1).numpy().reshape(c.shape);u=squash_unit(n.loc).numpy().reshape(c.shape)
                original=v1.simulate(f,c,req,mask,obs,'task_gru',ref,m.gru)
                np.testing.assert_array_equal(a,original['action']);close(u,original['fraction'],atol=2e-6)
                ep,t=np.nonzero(mask);h,ok=history(observe(f.features[c],mask),v1.WINDOW,ep,t);hh=b.history[b.missing]
                with torch.no_grad():converted=torch.cat((hh[...,:5]@m.feature_table(),hh[...,5:]),dim=-1)
                torch.testing.assert_close(converted,h,rtol=0,atol=0);torch.testing.assert_close(b.available[b.missing],ok,rtol=0,atol=0)
            for mode in s.MODES:
                m.mode=mode;m.configure();require(s.verify_scope(m,rec['initial'])==rec['initial'],'Unequal mode initialization')
    return ['All V1 signed subjects and original replay verified','18 immutable source hashes, exact 15-state kernel and resources','10 paired initial CPPO/GRU tensor groups and source checkpoints','separate forward/history checks against V1, and explicit trainability/buffer scope']


def verify_split(data,prefix,seed,count,train,entropy,prior_seen):
    track=v6.training_track(seed,episodes=count) if train else v6.bank(seed,count)
    for k,v in track.items():np.testing.assert_array_equal(data[prefix+'_'+k],v)
    cats=data[prefix+'_category'];states=data[prefix+'_markov_state'];req=data[prefix+'_required'];masks=data[prefix+'_mask'];kernel=dynamics.kernel('D')
    np.testing.assert_array_equal(kernel.category[states],cats);np.testing.assert_array_equal(kernel.states[states,1],track['age'])
    require(np.all(kernel.initial[states[:,0]]>0) and np.all(kernel.matrix[states[:,:-1],states[:,1:]]>0),'Invalid Markov transition')
    for a,b in zip(states,req,strict=True):
        key=(a.tobytes(),b.tobytes());require(key not in prior_seen,'Exact state+demand trajectory leaked');prior_seen.add(key)
    shape=(count*s.TEST_REPEATS,LENGTH) if prefix=='test' else (count,LENGTH)
    require(masks.shape==(16,*shape) and masks.dtype==bool,'Mask shape wrong')
    for i,(sc,mask) in enumerate(zip(s.SCENARIOS,masks,strict=True)):
        np.testing.assert_array_equal(mask,sample_missing(shape,sc,np.random.default_rng([*entropy,i])));close(mask.mean(),sc.rate)
        if sc.mode=='burst':
            for row in mask:
                edges=np.diff(np.r_[False,row,False].astype(np.int8));require(np.all(np.flatnonzero(edges==-1)-np.flatnonzero(edges==1)==sc.block),'Wrong burst size/cross episode')


def old_seen():
    data=v1.arrays(s.OLD/'stage2'/'trajectories_and_masks.npz');seen=set()
    for k in data:
        if k.endswith('_markov_state'):
            pre=k[:-len('_markov_state')]
            for a,b in zip(data[k],data[pre+'_required'],strict=True):seen.add((a.tobytes(),b.tobytes()))
    old=v1.arrays(v1.ARCH/'fresh_test.npz')
    for a,b in zip(old['markov_state'],old['required'],strict=True):seen.add((a.tobytes(),b.tobytes()))
    return seen


def verify_data(folder):
    dest=folder/'stage2';data=v1.arrays(dest/'trajectories_and_masks.npz');pro=read_json(dest/'split_provenance.json');seen=old_seen();seeds=set()
    require(not any(k.startswith('test_') for k in data) and len(pro)==10,'Test data or wrong splits in training stage')
    for pair in s.PAIRS:
        _,path=pair
        for split,count,base in [('train',100,220000),('validation',80,230000)]:
            prefix=f'{split}_{path}';seed=base+path;info=pro[prefix];require(info['seed']==seed and info['episodes']==count and seed not in seeds,'Split seed changed');seeds.add(seed)
            require(info['mask_entropy']==[[seed,3042,i] for i in range(16)],'Mask seeds wrong')
            verify_split(data,prefix,seed,count,split=='train',[seed,3042],seen)
        sched=v1.arrays(dest/'schedules'/f'seed-{pair[0]}.npz');rng=np.random.default_rng([*pair,s.SCHEDULE_SEED]);n=16*100
        required=np.concatenate([rng.permutation(n) for _ in range(4)]).reshape(400,16);np.testing.assert_array_equal(sched['order'],required)
        np.testing.assert_array_equal(sched['draw'],rng.random((400,256),dtype=np.float32));np.testing.assert_array_equal(sched['noise'],rng.standard_normal((400,256),dtype=np.float32))
        for piece in sched['order'].reshape(4,n):np.testing.assert_array_equal(np.sort(piece),np.arange(n))
    return data,seen


def validate_row(row,expected,atol=1e-12):
    for k,v in expected.items():close(float(row[k]),v,atol=atol)


def metrics(cats,req,action,frac):
    minutes,correct,done,reward=oldverify.score(cats,req,action,frac);_,_,_,fixed=oldverify.score(cats,req,action,env.DEFAULT_FRACTIONS[action])
    return {'reward':float(reward.mean()),'route_accuracy':float(correct.mean()),'completion':float(done.mean()),'budget_only_gain':float((reward-fixed).mean())},reward


def independently_replay_validation(model,bank):
    cats,req,masks=bank;f=s.view(model);ref={'action':f.route[cats].astype(np.uint8),'fraction':f.fraction[cats]}
    ref['reward']=oldverify.score(cats,req,ref['action'],ref['fraction'])[-1];result={k:[] for k in s.V_FIELDS}
    for mask in masks:
        trace={k:v.copy() for k,v in ref.items()}
        if mask.any():
            pred=oldverify.infer(f,cats,mask,model.obs,'task_gru',model=model.gru)
            for k in ('action','fraction'):trace[k][mask]=pred[k]
            trace['reward'][mask]=oldverify.score(cats[mask],req[mask],trace['action'][mask],trace['fraction'][mask])[-1]
        for k in result:result[k].append(trace[k])
    return {k:np.stack(v) for k,v in result.items()}


def verify_fit(folder,data,pair,obs,mode,signals,labels,initial_record,receipt):
    d=s.fit_dir(folder/'stage2',pair[0],obs,mode);record=read_json(d/'receipt.json');require(record==receipt,'Fit receipt differs')
    model=s.initial_model(pair,obs,mode,signals,labels);initial=s.fingerprints(model);before=s.snapshot(model)
    require(initial==initial_record['initial'] and record['source']==initial_record['source'],'Wrong paired initial state')
    require(record['rollouts']==400 and record['steps']==102400 and record['adam_steps']==1200,'Training budget differs')
    require(record['trainable_parameters']==sum(initial[k]['count'] for k in s.ALLOW[mode]),'Trainable parameter count differs')
    cats,req,terminal,_=s.train_arrays(data,pair[1]);sched=v1.arrays(folder/'stage2'/'schedules'/f'seed-{pair[0]}.npz');cat=cats[sched['order']].reshape(400,256);demand=req[sched['order']].reshape(400,256)
    raw=v1.arrays(d/'rollout.npz');require(set(raw)==set(s.RAW_FIELDS) and all(v.shape==(400,256) for v in raw.values()),'Missing raw rollout')
    require(np.all(np.isfinite(raw['mean'])) and np.all(np.isfinite(raw['std'])&(raw['std']>0)),'Invalid recorded continuous distribution')
    exact_latent=torch.from_numpy(raw['mean'])+torch.from_numpy(raw['std'])*torch.from_numpy(sched['noise']);torch.testing.assert_close(exact_latent,torch.from_numpy(raw['latent']),rtol=0,atol=0)
    np.testing.assert_array_equal(raw['fraction'],squash_unit(torch.from_numpy(raw['latent'])).numpy())
    require(np.all(sched['draw']>=raw['cdf_low']-1e-7) and np.all((sched['draw']<=raw['cdf_high']+1e-6)|(raw['action']==4)),'Discrete sample does not match common draws')
    reward=oldverify.score(cat,demand,raw['action'],raw['fraction'])[-1];np.testing.assert_array_equal(reward,raw['reward'])
    updates=v1.arrays(d/'updates.npz');u=updates['values'];g=updates['gradient_norms'];require(u.shape==(1200,len(s.UPDATE_FIELDS)) and g.shape==(1200,7) and tuple(updates['columns'])==s.UPDATE_FIELDS and tuple(updates['groups'])==s.GROUPS,'Optimizer evidence incomplete')
    np.testing.assert_array_equal(u[:,0],np.repeat(np.arange(1,401),3));np.testing.assert_array_equal(u[:,1],np.tile(np.arange(1,4),400))
    require(np.isfinite(u).all() and np.isfinite(g).all() and np.all(g>=0) and np.all(u[::3,-1]<1e-4),'Invalid gradient/ratio records')
    close(u[:,2],u[:,3]+.5*u[:,4],atol=1e-6);close(u[:,7],np.linalg.norm(g,axis=1),atol=2e-6,rtol=128*np.finfo(np.float32).eps)
    logs=s.rows(d/'training.csv');require(len(logs)==400,'Training logs missing')
    for ix,r in enumerate(logs):
        require(int(r['update'])==ix+1,'Wrong rollout index');stats,_=metrics(cat[ix],demand[ix],raw['action'][ix],raw['fraction'][ix]);stats['sampled_reward']=stats.pop('reward');stats['mean_loss']=u[ix*3:ix*3+3,2].mean();validate_row(r,stats)
    # Verify every validation checkpoint's recorded deterministic decisions and selection statistic.
    vc,vreq,vmask=s.val_arrays(data,pair[1]);vraw=v1.arrays(d/'validation_trace.npz');np.testing.assert_array_equal(vraw['updates'],s.CHECKPOINTS)
    require(all(vraw[k].shape==(9,16,80,16) for k in s.V_FIELDS),'Validation trace shape differs')
    vlogs=s.rows(d/'validation.csv');vcond=s.rows(d/'validation_conditions.csv');require(len(vlogs)==9 and len(vcond)==9*16,'Validation log coverage incomplete')
    val_rewards=[]
    for ix,step in enumerate(s.CHECKPOINTS):
        per=[]
        for j,scenario in enumerate(s.SCENARIOS):
            stats,rew=metrics(vc,vreq,vraw['action'][ix,j],vraw['fraction'][ix,j]);np.testing.assert_array_equal(rew,vraw['reward'][ix,j]);row=vcond[ix*16+j];require(int(row['update'])==step and row['scenario']==scenario.key,'Validation condition order wrong');validate_row(row,stats);per.append(stats)
        agg={'nonzero_'+k:np.mean([x[k] for x in per[1:]]) for k in per[0]}|{'full_'+k:v for k,v in per[0].items()}
        validate_row(vlogs[ix],agg);require(int(vlogs[ix]['update'])==step,'Wrong validation checkpoint');val_rewards.append(agg['nonzero_reward'])
    selected=s.CHECKPOINTS[int(np.argmax(val_rewards))];require(record['selected_update']==selected,'Selected checkpoint is not earliest max of validation only')
    close(record['best_validation_reward'],max(val_rewards));close(record['final_validation_reward'],val_rewards[-1]);close(record['initial_validation_reward'],val_rewards[0])
    fingerprints=read_json(d/'validation_fingerprints.json');require([r['update'] for r in fingerprints]==list(s.CHECKPOINTS),'Intermediate fingerprints missing')
    for check in fingerprints:
        for k in s.GROUPS:
            require(check['fingerprints'][k]['buffers']==initial[k]['buffers'],'A normalization buffer changed at validation')
            if k not in s.ALLOW[mode]:require(check['fingerprints'][k]==initial[k] and check['delta_l2'][k]==0,'A frozen parameter changed at validation')
    deltas={};fp={}
    for tag,step in [('selected',selected),('final',400)]:
        file=d/f'{tag}.pt';require(digest(file)==record[tag+'_sha256'],'Saved checkpoint file changed');m,meta=s.reload_model(file,pair,obs,mode,signals,labels);require(meta['update']==step,'Incorrect checkpoint update')
        fp[tag]=s.fingerprints(m);deltas[tag]=s.l2_changes(m,before);ix=s.CHECKPOINTS.index(step)
        require(fp[tag]==fingerprints[ix]['fingerprints'],'Saved checkpoint differs from that validation point')
        replay=independently_replay_validation(m,(vc,vreq,vmask))
        for k in s.V_FIELDS:np.testing.assert_array_equal(replay[k],vraw[k][ix])
    for i,k in enumerate(s.GROUPS):
        item=record['groups'][k];require(item['allowed']==(k in s.ALLOW[mode]) and item['initial']==initial[k] and item['final']==fp['final'][k] and item['selected']==fp['selected'][k],'Module receipt mismatch')
        require(item['nonzero_gradient_steps']==np.count_nonzero(g[:,i]),'Nonzero gradient count differs');close(item['max_gradient_norm'],g[:,i].max());close(item['mean_gradient_norm'],g[:,i].mean())
        for tag in ('final','selected'):close(item[f'actual_{tag}_delta_l2'],deltas[tag][k])
        counts=item['optimizer_parameter_steps']
        if k not in s.ALLOW[mode]:require(not counts and np.all(g[:,i]==0) and deltas['final'][k]==deltas['selected'][k]==0,'Frozen parameter actually trained')
        else:require(len(counts)==len(list(model.groups()[k].parameters())) and all(0<=x<=1200 for x in counts),'Adam parameter step audit malformed')
    return vraw,record


def verify2(folder):
    s.gate(folder,1);data,seen=verify_data(folder);d=folder/'stage2';records=read_json(d/'fit_receipts.json');require(len(records)==30,'Not 30 fits')
    initials={(x['seed'],x['observation']):x for x in read_json(folder/'stage1'/'initial_fingerprints.json')};receipts={(x['seed'],x['observation'],x['mode']):x for x in records};require(len(receipts)==30,'Duplicated fit')
    smoke=read_json(d/'gradient_smoke.json');require(len(smoke)==6 and all(x['optimizer_steps']==0 for x in smoke),'Unexpected smoke training')
    _,_,signals,labels,_,_=v1.inputs()
    for pair in s.PAIRS:
        for obs in s.OBS:
            common=None
            for mode in s.MODES:
                rec=receipts[pair[0],obs,mode];raw,_=verify_fit(folder,data,pair,obs,mode,signals,labels,initials[pair[0],obs],rec)
                initial={k:raw[k][0] for k in s.V_FIELDS}
                if common is None:common=initial
                else:
                    for k in s.V_FIELDS:np.testing.assert_array_equal(initial[k],common[k])
            # Confirm the unchanged V1 model's initial checkpoint independently.
            m=s.initial_model(pair,obs,'A',signals,labels);actual=independently_replay_validation(m,s.val_arrays(data,pair[1]))
            for k in s.V_FIELDS:np.testing.assert_array_equal(actual[k],common[k])
            print(f'Verified 3 fits and identical initial validation: {pair[0]}/{obs}',flush=True)
    return ['10 disjoint original-generator fitting banks and V1 mask mechanisms','all four permutations and shared sampled uniform/normal RNG verified per pair','30 fits, 3072000 interactions, 36000 Adam calls; original sampled scoring independently recomputed','all nine validation points scored from actual recorded decisions; selected and final weights reloaded and replayed','every trainable/frozen module gradient, parameter hash and actual L2 update compared; buffer hashes unchanged']


def verify3(folder):
    s.gate(folder,2);_,seen=verify_data(folder);dest=folder/'stage3';data=v1.arrays(dest/'test_trajectories_and_masks.npz');pro=read_json(dest/'test_provenance.json')
    require(pro['seed']==s.TEST_SEED and pro['episodes']==191 and pro['repeats']==5 and pro['generated_after_stage2'],'Wrong test provenance')
    verify_split(data,'test',s.TEST_SEED,191,False,[s.TEST_MASK_SEED],seen);cats,req,sw,masks=v1.test_bank(data);off=np.r_[0,np.cumsum(masks.sum(axis=(1,2)))];posterior=v1.arrays(dest/'analytic_posterior.npz');np.testing.assert_array_equal(posterior['offsets'],off)
    for i,mask in enumerate(masks):close(posterior['posterior'][off[i]:off[i+1]],oldverify.independent_posterior(cats,mask))
    metrics_rows=s.rows(dest/'metrics.csv');lookup={(int(r['seed']),r['observation'],r['method'],r['scenario'],r['subset']):r for r in metrics_rows};require(len(lookup)==len(metrics_rows),'Duplicate test metric keys')
    retention_rows={(int(r['seed']),r['observation'],r['method']):r for r in s.rows(dest/'v7_retention.csv')};retention_arrays=v1.arrays(dest/'v7_retention_actions.npz');require(len(retention_rows)==40,'Wrong old holdout coverage')
    old=v1.arrays(v1.ARCH/'fresh_test.npz');oc,oreq,osw=old['category'],old['required'],old['switched'];oldout=v1.arrays(v1.ARCH/'test_outcomes.npz');_,_,signals,labels,_,_=v1.inputs();count=0;decisions=0
    for pair in s.PAIRS:
        for obs in s.OBS:
            raw=v1.arrays(dest/'raw'/f'seed-{pair[0]}-{obs}.npz');np.testing.assert_array_equal(raw['offsets'],off);require(tuple(raw['methods'])==s.METHODS,'Missing reference or train method')
            methods=s.method_views(folder,pair,obs,signals,labels)
            for j,name in enumerate(s.METHODS):
                f,gru,kind=methods[name];ref={'action':f.route[cats].astype(np.uint8),'fraction':f.fraction[cats],'state_pred':cats.astype(np.uint8),
                    'mse':np.zeros(cats.shape,np.float32),'p_correct':f.policy.probabilities[cats,CORRECT_DESK[cats]]}
                ref['reward']=oldverify.score(cats,req,ref['action'],ref['fraction'])[-1]
                for k,v in ref.items():np.testing.assert_array_equal(v,raw['ref_'+k][j])
                for i,(sc,mask) in enumerate(zip(s.SCENARIOS,masks,strict=True)):
                    sl=slice(off[i],off[i+1]);trace={k:v.copy() for k,v in ref.items()}
                    if mask.any() and kind!='full':
                        pred=oldverify.infer(f,cats,mask,obs,kind,model=gru,post=posterior['posterior'][sl]);
                        for k,v in pred.items():np.testing.assert_array_equal(v,raw['missing_'+k][j,sl])
                    for k in v1.FIELDS:trace[k][mask]=raw['missing_'+k][j,sl]
                    if kind=='full':
                        for k in v1.FIELDS:np.testing.assert_array_equal(trace[k],ref[k])
                    for subset,sel in v1.scopes(mask,sw).items():
                        if not sel.any():continue
                        key=(pair[0],obs,name,sc.key,subset);row=lookup.pop(key);require(int(row['test_n'])==mask.size and int(row['missing_n'])==mask.sum(),'Evaluation dimensions changed')
                        oldverify.validate_measurement(row,cats,req,mask,sw,trace);count+=1
                    decisions+=mask.size
                if name in ('A0',*s.MODES):
                    prefix=f'{pair[0]}_{obs}_{name}';np.testing.assert_array_equal(retention_arrays[prefix+'_route'],f.route);np.testing.assert_array_equal(retention_arrays[prefix+'_fraction'],f.fraction)
                    oldref=v1.reference(f,oc,oreq);row=retention_rows[pair[0],obs,name];oldverify.validate_measurement(row,oc,oreq,np.zeros_like(oc,dtype=bool),osw,oldref)
                    if name in ('A0','A'):np.testing.assert_array_equal(oldref['reward'],oldout[f'cppo_{pair[0]}__reward'])
            print(f'Verified 9 test methods and original holdout: {pair[0]}/{obs}',flush=True)
    require(not lookup and count==len(metrics_rows),'Unverified metric rows');require(decisions==5*2*9*16*191*5*16,'Test evaluation count wrong')
    return ['new independent 191-episode test generated after all selected checkpoints locked','all V1 reference methods/zero-fill controls retained; identical test masks and demand','analytic causal posterior independently filtered','all fitted and reference weights replayed on full/missing positions',f'{count} metric rows / {decisions} evaluation decisions and 40 old V7 full-holdout rows independently scored']


def verify4(folder):
    s.gate(folder,3)
    from scripts.chapter4 import analyze_scheme_d_gru_cppo_v2 as analysis
    return analysis.verify_outputs(folder)


def main():
    a=argparse.ArgumentParser();a.add_argument('stage',type=int,choices=(1,2,3,4));a.add_argument('run',type=Path);args=a.parse_args();v6.v5.v4.setup_torch();t=time.perf_counter();n=args.stage;folder=args.run
    checks=globals()[f'verify{n}'](folder);dest=folder/f'stage{n}';subjects=s.subjects(dest)
    paths=[Path('TASK.md'),Path('PLAN.md'),Path(s.__file__).relative_to(Path.cwd()),Path(__file__).relative_to(Path.cwd())]
    if n==1:paths.extend([folder/'v1_replay.json',folder/'plan_check.json'])
    if n==4:paths.append(Path('scripts/chapter4/analyze_scheme_d_gru_cppo_v2.py'))
    if n>1:paths.append(folder/f'stage{n-1}'/'verification.json')
    subjects.update({str(p):digest(p) for p in paths})
    write_json(dest/'verification.json',{'task_id':s.TASK,'run_id':s.RUN_ID,'input_version':s.BASE,'stage':n,'producer':'single-agent:experiment-program','reviewer':'single-agent:separate-programmatic-verifier','native_independent_agent':False,'verdict':'PASS','subjects':subjects,'checks':checks,'seconds':time.perf_counter()-t})
    print(f'Stage {n} PASS: '+'; '.join(checks),flush=True)

if __name__=='__main__':main()
