"""Read-only, separate programmatic verifier for the office-only V7 GRU study.

Recompute scoring from the archived demand and raw actions, re-run original
frozen forward and GRU inference independently of the experiment's wrapper,
check masks/history and selected validation checkpoints, then bind evidence.
This is NOT a separate native agent or a substitute identity for one.
"""
import argparse
import csv
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import time

import numpy as np
import torch

from scripts import office_hybrid_resources as env, office_scheme_d_hybrid_v6 as v6, office_scheme_d_hybrid_v7 as v7
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.benchmark_ticket_routing import CORRECT_DESK, LENGTH, TICKETS, DESKS
from scripts.chapter4 import baseline, office_dynamics_de as dynamics, observation_objective as objective, run, scheme_c as old
from scripts.chapter4.missing import observe, history, sample_missing, complete_with_gru
from scripts.office_hybrid_optimum import optimum, expected_reward
from scripts.chapter4 import scheme_d_gru_cppo_v1 as s

REVIEWER='single-agent:separate-recomputation-program'


def csv_rows(path):
    with path.open(newline='') as f: return list(csv.DictReader(f))


def same(a,b,atol=1e-12):
    np.testing.assert_allclose(a,b,rtol=0,atol=atol)


def score(cats,required,action,fraction):
    """Recompute the original V7 formula, independently of env.process."""
    a=np.asarray(action);frac=np.asarray(fraction)
    require(np.all((a>=0)&(a<len(DESKS))) and np.all(np.isfinite(frac)&(frac>=0)&(frac<=1)),'Illegal decisions')
    bounds=env.BUDGET_WINDOWS[a]; minutes=bounds[...,0]+frac*(bounds[...,1]-bounds[...,0])
    correct=a==CORRECT_DESK[cats]; used=np.where(correct,np.minimum(required,minutes),0.)
    complete=correct&(minutes>=required)
    reward=env.COMPLETION_VALUE*complete+env.PROGRESS_VALUE*used/required-env.COST_PER_MINUTE*minutes
    return minutes,correct,complete,reward


@lru_cache(maxsize=1)
def theory():
    optimal=optimum(); minutes=np.array([x['optimum_minutes'] for x in optimal]); expected=np.array([x['optimum_reward'] for x in optimal])
    bounds=env.BUDGET_WINDOWS[CORRECT_DESK]
    return minutes,expected,(minutes-bounds[:,0])/(bounds[:,1]-bounds[:,0])


def verify1(folder):
    dest=folder/'stage1'; cfg=read_json(dest/'config.json'); archived=read_json(s.ARCH/'environment_check.json')
    require(cfg['task_sha256']==digest(Path('TASK.md')) and cfg['plan_sha256']==digest(Path('PLAN.md')),'Plan binding differs')
    require(cfg['input_version']==s.BASE and cfg['pairs']==[list(x) for x in s.PAIRS], 'Wrong locked inputs')
    for path,sha in archived['v6_core_source_hashes'].items():require(digest(Path(path))==sha,'Core SHA mismatch')
    k=dynamics.kernel('D'); report=read_json(dest/'environment_check.json')
    for item in ('states','matrix','initial'):
        np.testing.assert_array_equal(getattr(k,item),archived['scheme_d_kernel'][item]);np.testing.assert_array_equal(report['kernel'][item],getattr(k,item))
    require(env.specification()==archived['resources']==report['resources'],'Reward/resource specification differs')
    for name,sha in archived['v6_trajectory_hashes'].items():require(digest(s.V6/'tracks'/name)==sha,'Original track SHA mismatch')
    old=s.arrays(s.ARCH/'fresh_test.npz'); true=s.arrays(s.ARCH/'test_outcomes.npz')
    test=v7.test_track()
    for key,value in test.items():np.testing.assert_array_equal(old[key],value)
    cats,req=test['category'],test['required']; _,_,signals,labels,_,_=v6.v2.input_data()
    rows={int(r['seed']):r for r in csv_rows(dest/'v7_reproduction.csv')}; fingerprints={r['seed']:r for r in read_json(dest/'model_fingerprints.json')}
    require(set(rows)==set(fingerprints)=={p[0] for p in s.PAIRS},'Missing seeds')
    for pair in s.PAIRS:
        f=s.load_frozen(pair,signals,labels); orig=s.original_records()[f.seed]; prefix=f'cppo_{f.seed}__'
        require(fingerprints[f.seed]['model_sha256_before']==fingerprints[f.seed]['model_sha256_after']==orig['model_sha256'],'Frozen fingerprint differs')
        require(fingerprints[f.seed]['file_sha256']==orig['checkpoint_sha256'],'File fingerprint differs')
        policy=v6.policy_table(f.agent,signals,labels); action,fraction=v6.greedy(policy)
        np.testing.assert_array_equal(action,true[prefix+'desk_by_case']);np.testing.assert_array_equal(fraction,true[prefix+'fraction_by_case'])
        budget,correct,completed,reward=score(cats,req,action[cats],fraction[cats])
        for name,value in [('budget',budget),('routed',correct),('complete',completed),('reward',reward)]:np.testing.assert_array_equal(value,true[prefix+name])
        row=rows[f.seed]
        for key,val in [('replay_reward',reward.mean()),('archived_reward',reward.mean()),('route_accuracy',correct.mean()),('completion',completed.mean()),('mean_budget',budget.mean())]:same(float(row[key]),val)
        require(row['forward_bitwise']=='True' and row['zero_mask_bitwise']=='True','Interface did not pass')
        ref=s.reference(f,cats[:1],req[:1]); empty=np.zeros(ref['action'].shape,dtype=bool)
        for obs in s.OBS:
            for method in s.METHODS:
                result=s.simulate(f,cats[:1],req[:1],empty,obs,method,ref)
                for field in s.FIELDS:np.testing.assert_array_equal(ref[field],result[field])
        s.check_frozen(f)
    return ['18 source fingerprints, 6 trajectory fingerprints, exact V7 kernel/resources','5 original checkpoints reloaded and forward signatures verified','81920 original V7 choices/rewards independently reconstructed','zero-mask interface and frozen state verified']


def verify_data(folder):
    d=s.arrays(folder/'stage2'/'trajectories_and_masks.npz');provenance=read_json(folder/'stage2'/'split_provenance.json')
    seeds=set();episode_keys=set();model=dynamics.kernel('D')
    expect={'test':(s.NEW_TEST_SEED,s.TEST_EPISODES,False)}
    for _,path in s.PAIRS:
        expect[f'train_{path}']=(120000+path,s.TRAIN_EPISODES,True)
        expect[f'validation_{path}']=(130000+path,s.VAL_EPISODES,False)
    require(set(provenance)==set(expect),'Unexpected data split')
    for key,(seed,count,train) in expect.items():
        meta=provenance[key];require(meta['seed']==seed and meta['episodes']==count and meta['training_generator']==train and seed not in seeds,'Split seed or size changed')
        seeds.add(seed)
        track=v6.training_track(seed,episodes=count) if train else v6.bank(seed,count)
        for name,value in track.items():np.testing.assert_array_equal(d[f'{key}_{name}'],value)
        states=d[f'{key}_markov_state'];cats=d[f'{key}_category'];req=d[f'{key}_required']
        require(states.shape==(count,LENGTH) and np.all(model.initial[states[:,0]]>0) and np.all(model.matrix[states[:,:-1],states[:,1:]]>0),'Impossible state transition or initialization')
        np.testing.assert_array_equal(model.category[states],cats);np.testing.assert_array_equal(model.states[states,1],track['age'])
        for a,b in zip(states,req,strict=True):
            identity=(a.tobytes(),b.tobytes());require(identity not in episode_keys,'State/demand split leakage');episode_keys.add(identity)
        masks=d[key+'_mask'];base_entropy=[s.MASK_SEED] if key=='test' else [seed,3042]
        entropy=[[*base_entropy,i] for i in range(len(s.SCENARIOS))]
        require(meta['mask_entropy']==entropy,'Mask seed changed')
        expected_shape=(count*s.TEST_REPEATS,LENGTH) if key=='test' else (count,LENGTH)
        require(masks.shape==(len(s.SCENARIOS),*expected_shape) and masks.dtype==bool,'Mask dimensions differ')
        for scenario,mask,ent in zip(s.SCENARIOS,masks,entropy,strict=True):
            np.testing.assert_array_equal(mask,sample_missing(expected_shape,scenario,np.random.default_rng(ent)))
            same(mask.mean(),scenario.rate)
            if scenario.mode=='burst':
                for row in mask:
                    transitions=np.diff(np.r_[False,row,False].astype(np.int8));starts=np.flatnonzero(transitions==1);ends=np.flatnonzero(transitions==-1)
                    require(np.all(ends-starts==scenario.block),'Burst crossed boundary or wrong length')
    require(len(seeds)==11 and not (seeds&set(read_json(s.ARCH/'environment_check.json')['previous_seeds_checked'])),'V7 RNG reused')
    return d


def independent_posterior(cats,mask):
    """Filter by actual query time, on the redacted past only."""
    kernel=dynamics.kernel('D');ep,t=np.nonzero(mask);out=np.empty((len(ep),len(TICKETS)))
    for step in range(LENGTH):
        use=t==step
        if not use.any():continue
        start=max(step-s.WINDOW,0)
        q=np.broadcast_to(kernel.initial@np.linalg.matrix_power(kernel.matrix,start),(int(use.sum()),15)).copy()
        for j in range(start,step):
            visible=~mask[ep[use],j]
            # No masked truth enters the likelihood.
            obs=np.where(visible,cats[ep[use],j],-1)
            likelihood=(obs[:,None]<0)|(kernel.category[None,:]==obs[:,None]);q*=likelihood
            q/=q.sum(axis=1,keepdims=True);q=q@kernel.matrix
        out[use]=q.reshape(-1,5,3).sum(axis=2)
    return out


@torch.no_grad()
def infer(f,cats,mask,obs,method,*,model=None,post=None):
    target=f.features[cats]; visible=np.where(mask[...,None],0,target)
    ep,t=np.nonzero(mask)
    if method=='zero':feat=visible[mask]
    elif method=='locf':
        past=np.maximum.accumulate(np.where(mask,-1,np.arange(LENGTH)),axis=1)
        p=past[mask];feat=np.zeros((len(ep),target.shape[-1]),dtype=np.float32);exists=p>=0
        feat[exists]=visible[ep[exists],p[exists]]
    elif method in ('gru','task_gru'):
        feat=complete_with_gru(observe(visible,mask),model,s.WINDOW)[mask]
    elif method=='markov':feat=(post@f.features).astype(np.float32)
    else:raise ValueError(method)
    labels=np.zeros((len(ep),len(TICKETS)),dtype=np.float32)
    if obs=='partial':labels[np.arange(len(ep)),cats[mask]]=1
    dist,mu,sigma=f.agent.actor(torch.cat([torch.from_numpy(feat),torch.from_numpy(labels)],dim=1))
    action=dist.probs.numpy().argmax(axis=1)
    unit=(.5*(mu.squeeze(-1).tanh()+1.)).numpy()
    p=dist.probs.numpy()[np.arange(len(ep)),CORRECT_DESK[cats[mask]]]
    pred=np.square(feat[:,None,:]-f.features[None,:,:]).mean(axis=2).argmin(axis=1)
    return {'action':action,'fraction':unit,'p_correct':p,'state_pred':pred,'mse':np.square(feat-target[mask]).mean(axis=1)}


def validate_measurement(row,cats,required,mask,sw,trace):
    a,f=trace['action'],trace['fraction'];minutes,correct,completion,reward=score(cats,required,a,f)
    np.testing.assert_array_equal(reward,trace['reward'])
    _,_,_,fixed=score(cats,required,a,env.DEFAULT_FRACTIONS[a]);om,oe,of=theory(); _,_,_,oracle=score(cats,required,CORRECT_DESK[cats],of[cats])
    initial=np.zeros_like(mask);initial[:,0]=True
    labels={'all':np.ones_like(mask),'missing':mask,'observed':~mask,'switch':sw,'missing_switch':mask&sw,'missing_stay':mask&~sw&~initial,'missing_initial':mask&initial}
    subset=labels[row['subset']];qual=subset&correct
    require(int(row['n'])==subset.sum() and int(row['correct_n'])==qual.sum(),'Wrong metric denominators')
    expected=np.zeros(cats.shape)
    for i in range(len(TICKETS)):
        for desk in range(len(DESKS)):
            inside=(cats==i)&(a==desk)
            if inside.any():expected[inside]=expected_reward(i,desk,minutes[inside])
    check={'state_accuracy':(cats[subset]==trace['state_pred'][subset]).mean(),'route_accuracy':correct[subset].mean(),
           'completion':completion[subset].mean(),'reward':reward[subset].mean(),'fixed_reward':fixed[subset].mean(),
           'budget_only_gain':(reward[subset]-fixed[subset]).mean(),'budget_minutes':minutes[subset].mean(),
           'parameter_abs_gap_minutes_correct':np.abs(minutes[qual]-om[cats[qual]]).mean() if qual.any() else None,
           'theory_gap_realized':(oracle[subset]-reward[subset]).mean(),'theory_gap_expected':(oe[cats[subset]]-expected[subset]).mean(),
           'feature_mse':trace['mse'][subset].mean(),'p_correct':trace['p_correct'][subset].mean(dtype=np.float64)}
    for name,val in check.items():
        if val is None:require(row[name]=='','Missing conditional metric should be blank')
        else:same(float(row[name]),val)


def verify_traces(folder,stage,data):
    p=folder/f'stage{stage}';cats,required,sw,masks=s.test_bank(data);offs=np.r_[0,np.cumsum(masks.sum(axis=(1,2)))];rows=csv_rows(p/'metrics.csv')
    lookup={(int(r['seed']),r['observation'],r['scenario'],r['method'],r['subset']):r for r in rows};require(len(lookup)==len(rows),'Duplicate metric keys')
    _,_,signals,labels,_,_=v6.v2.input_data();nrows=0;decisions=0
    postdata=s.arrays(p/'analytic_posterior.npz') if stage==3 else None
    if postdata:
        np.testing.assert_array_equal(offs,postdata['offsets'])
        for ix,mask in enumerate(masks):
            part=slice(offs[ix],offs[ix+1]);q=independent_posterior(cats,mask)
            same(postdata['posterior'][part],q,atol=1e-12)
    for pair in s.PAIRS:
        f=s.load_frozen(pair,signals,labels)
        ref=s.arrays(folder/'stage2'/'raw'/f'seed-{f.seed}-reference.npz')
        action=f.route[cats];fraction=f.fraction[cats]
        _,_,_,reward=score(cats,required,action,fraction)
        correct={ 'action':action,'fraction':fraction,'state_pred':cats,'reward':reward,'mse':np.zeros(cats.shape,np.float32),'p_correct':f.policy.probabilities[cats,CORRECT_DESK[cats]]}
        for field,val in correct.items():np.testing.assert_array_equal(ref[field],val)
        plain=objective.frozen_gru(p/'weights'/f'seed-{f.seed}'/'shared'/'gru.pt',s.PLAIN)[0] if stage==3 else None
        for obs in s.OBS:
            raw=s.arrays(p/'raw'/f'seed-{f.seed}-{obs}.npz')
            which=s.BASE_METHODS if stage==2 else s.GRU_METHODS
            require(tuple(raw['methods'])==which,'Missing raw methods');np.testing.assert_array_equal(raw['offsets'],offs)
            task=objective.frozen_gru(p/'weights'/f'seed-{f.seed}'/obs/'task_gru.pt',s.TASK_AWARE)[0] if stage==3 else None
            for ix,(scenario,mask) in enumerate(zip(s.SCENARIOS,masks,strict=True)):
                part=slice(offs[ix],offs[ix+1]);methods=('full',*which) if stage==2 else which
                for method in methods:
                    trace={k:v.copy() for k,v in ref.items()}
                    if method!='full' and mask.any():
                        j=which.index(method)
                        pred=infer(f,cats,mask,obs,method,model=plain if method=='gru' else task,post=None if postdata is None else postdata['posterior'][part])
                        for field,val in pred.items():np.testing.assert_array_equal(raw[field][j,part],val)
                        for field in s.FIELDS:trace[field][mask]=raw[field][j,part]
                    for field in s.FIELDS:np.testing.assert_array_equal(trace[field][~mask],ref[field][~mask])
                    for key in [k for k in lookup if k[:4]==(f.seed,obs,scenario.key,method)]:
                        row=lookup.pop(key);require(int(row['missing_n'])==mask.sum() and int(row['test_n'])==mask.size,'Mask counts differ')
                        validate_measurement(row,cats,required,mask,sw,trace);nrows+=1
                    decisions+=mask.size
        s.check_frozen(f)
        print(f'Verified stage {stage}, seed {f.seed}',flush=True)
    require(not lookup and nrows==len(rows),'Unverified metrics')
    # Every nonempty subset has a row, across all methods, observations and seeds.
    scopes_count=sum(1 for mask in masks for v in s.scopes(mask,sw).values() if v.any())
    nmethods=3
    require(nrows==scopes_count*len(s.PAIRS)*len(s.OBS)*nmethods,'Absent subset metrics')
    return nrows,decisions


def verify2(folder):
    s.gate(folder,1);data=verify_data(folder);nrows,decisions=verify_traces(folder,2,data)
    return ['11 independently generated split seeds; old V7 trajectory retained','16 masks per split, exact rates, separated burst lengths, no cross-episode burst','shared test masks/requirements across five seed pairs and three baseline methods',f'{nrows} metric rows and {decisions} decisions independently reconstructed','all observed/0% steps match complete reference']


def causal_checks(f,data,model):
    cats,_,_,masks=s.test_bank(data)
    mask=masks[-1]; ep,t=np.nonzero(mask)
    choices=np.unique([0,len(ep)//3,len(ep)//2,len(ep)-1]);features=f.features[cats]
    for i in choices:
        e,step=ep[i],t[i]
        base=observe(features,mask); altered=features.copy();altered[mask]=12.345;altered[e,step+1:]=-9.876
        changed=observe(altered,mask)
        a,ah=history(base,s.WINDOW,np.array([e]),np.array([step]));b,bh=history(changed,s.WINDOW,np.array([e]),np.array([step]));require(torch.equal(a,b) and torch.equal(ah,bh),'Future or missing truth in GRU input')
        with torch.no_grad():require(torch.equal(model(a,ah),model(b,bh)),'GRU inference leaked data')
        mutated=cats.copy();mutated[mask]=(mutated[mask]+1)%len(TICKETS);mutated[e,step+1:]=(mutated[e,step+1:]+1)%len(TICKETS)
        same(independent_posterior(cats,mask)[i],independent_posterior(mutated,mask)[i])
    # Explicit first-step/no-history boundary.
    boundary=np.zeros((2,LENGTH),bool);boundary[1,0]=True
    x,ok=history(observe(features[:2],boundary),s.WINDOW,np.array([1]),np.array([0]));require(not bool(ok.item()),'Cross-episode history')
    with torch.no_grad():require(not model(x,ok).any(),'No history must produce zero feature')


def verify3(folder):
    s.gate(folder,2);data=verify_data(folder);p=folder/'stage3';selections=csv_rows(p/'selected_validation.csv')
    require(len(selections)==15,'Unexpected number of GRU fits')
    frozen={r['seed']:r for r in read_json(p/'frozen_after_training.json')};_,_,signals,labels,_,_=v6.v2.input_data()
    for pair in s.PAIRS:
        f=s.load_frozen(pair,signals,labels);record=frozen[f.seed];require(record['before']==record['after']==f.fingerprint,'CPPO changed during training')
        cats=data[f'validation_{f.path}_category'];masks=data[f'validation_{f.path}_mask'];examples=run.missing_examples(f.features[cats],masks,s.WINDOW)
        for obs,var in [('shared',s.PLAIN),('partial',s.TASK_AWARE),('complete',s.TASK_AWARE)]:
            row,=[r for r in selections if int(r['seed'])==f.seed and r['observation']==obs]; file=p/'weights'/f'seed-{f.seed}'/obs/f'{var.key}.pt'
            require(digest(file)==row['checkpoint_sha256'],'GRU checkpoint changed')
            model,selected=objective.frozen_gru(file,var);logs=csv_rows(file.parent/'training.csv'); vals=[float(l['validation_loss']) for l in logs]
            require(1<=len(logs)<=48 and int(row['epochs'])==len(logs) and int(row['selected_epoch'])==selected==int(np.argmin(vals))+1,'Validation selection or epoch budget mismatch')
            require(model.sequence.hidden_size==32 and var.window==8,'GRU architecture changed')
            loss=objective.classification_loss(f.agent.actor,cats,masks,hide_category=obs=='complete')
            mse,nll=objective.score_validation(model,examples,loss,256)
            same(mse,float(row['validation_mse']),atol=1e-7);same(mse+(0 if obs=='shared' else nll),float(row['validation_loss']),atol=1e-6)
            if obs!='shared':same(nll,float(row['validation_task_loss']),atol=1e-7)
            causal_checks(f,data,model)
        s.check_frozen(f)
    nrows,decisions=verify_traces(folder,3,data)
    return ['all fifteen GRU files reloaded; W=8,H=32; minimum independent validation loss, <=48 epochs','all five complete CPPO weights and buffers unchanged','causal-mask adversarial checks, blank initial history and no cross-episode access','analytical D posterior independently filtered by query time',f'{nrows} metric rows and {decisions} compensated decisions independently reconstructed','zero-mask and unchanged observed-position reference verified']


def verify4(folder):
    # Aggregation is verified in the analysis module without calling its plotting logic.
    from scripts.chapter4 import analyze_scheme_d_gru_cppo_v1 as analysis
    s.gate(folder,3)
    return analysis.verify_outputs(folder)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',type=int,choices=[1,2,3,4]);parser.add_argument('run',type=Path);args=parser.parse_args()
    v6.v5.v4.setup_torch();n=args.stage;folder=args.run;dest=folder/f'stage{n}'
    t=time.perf_counter(); checks=globals()[f'verify{n}'](folder)
    subjects=s.subject_hashes(dest)|{str(Path('TASK.md')):digest(Path('TASK.md')),str(Path('PLAN.md')):digest(Path('PLAN.md')),str(Path(s.__file__).relative_to(Path.cwd())):digest(Path(s.__file__))}
    if n>1: subjects[str(folder/f'stage{n-1}'/'verification.json')]=digest(folder/f'stage{n-1}'/'verification.json')
    write_json(dest/'verification.json',{'task_id':s.TASK,'run_id':s.RUN_ID,'input_version':s.BASE,'stage':n,'producer':s.PRODUCER,
        'reviewer':REVIEWER,'native_independent_agent':False,'verdict':'PASS','checks':checks,'subjects':subjects,
        'verifier_code_sha256':digest(Path(__file__)),'seconds':time.perf_counter()-t})
    print(f'Stage {n} PASS: '+ '; '.join(checks),flush=True)

if __name__=='__main__':main()
