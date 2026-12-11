"""Four-stage, frozen V7 Scheme D OFFICE-ticket observation compensation study.

All dynamics, demand, mapping, reward, model architecture and GRU training
functions are inherited unchanged. This module only adapts observation and
joint-policy evaluation, preserving the original complete-observation path.
"""
import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from functools import lru_cache
import platform
import time
from unittest.mock import patch

import numpy as np
import torch

from scripts import office_scheme_d_hybrid_v7 as v7, office_scheme_d_hybrid_v6 as v6
from scripts import office_hybrid_resources as env
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.benchmark_ticket_routing import CORRECT_DESK, LENGTH, TICKETS, DESKS, write_csv
from scripts.chapter4 import baseline, scheme_c as old, run, observation_objective as objective, supplement
from scripts.chapter4 import office_dynamics_de as dynamics
from scripts.chapter4.missing import observe, last_observed, complete_with_gru
from scripts.office_hybrid_optimum import optimum, expected_reward

BASE = '0438edf4c0cc93d48a1e0a95a5a4c125c6dd9fd5'
TASK = 'CH4-D-GRU-CPPO-V1'
RUN_ID = 'chapter4-scheme-d-gru-cppo-v1'
ARCH = Path('results/workflow/office-scheme-d-hybrid-v7')
V6 = v7.V6
PAIRS = v7.PAIRS
GRU_SEEDS = tuple(s for s, _ in PAIRS)
SCENARIOS = old.SCENARIOS
OBS = old.OBSERVATIONS
METHODS = ('full', 'zero', 'locf', 'gru', 'task_gru', 'markov')
BASE_METHODS = ('zero', 'locf')
GRU_METHODS = ('gru', 'task_gru', 'markov')
PLAIN, TASK_AWARE = old.VARIANTS
WINDOW = old.WINDOW
PROFILE = replace(old.PROFILES['formal'], pairs=tuple(range(len(PAIRS))), ppo_episodes=v7.EPISODES)
TRAIN_EPISODES, VAL_EPISODES = PROFILE.split_episodes
TEST_EPISODES, TEST_REPEATS = 191, old.TEST_REPEATS
NEW_TEST_SEED, MASK_SEED = 140001, 150001
FIELDS = ('action', 'fraction', 'state_pred', 'p_correct', 'mse', 'reward')
STAGE_NAMES = {1:'stage1', 2:'stage2', 3:'stage3', 4:'stage4'}
PRODUCER = 'single-agent:scheme_d_gru_cppo_v1'


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def budget():
    state = read_json(Path('FEEDBACK.json'))
    if state['run_id'] == RUN_ID and not state.get('block_reason') and not state.get('acceptance'):
        require(time.time() - state['started_at'] < state['wall_budget_seconds'], 'Wall budget exhausted')


def subject_hashes(folder):
    return {str(p):digest(p) for p in sorted(folder.rglob('*')) if p.is_file() and p.name != 'verification.json'}


def gate(folder, n):
    evidence = read_json(folder / STAGE_NAMES[n] / 'verification.json')
    require(evidence['verdict'] == 'PASS' and evidence['stage'] == n and evidence['input_version'] == BASE,
            f'Stage {n} did not pass')
    for name, value in evidence['subjects'].items():
        require(digest(Path(name)) == value, f'Gate {n} artifact changed: {name}')
    return evidence


def new_stage(folder, n):
    budget()
    if n > 1:
        gate(folder, n-1)
    dest = folder / STAGE_NAMES[n]
    require(not dest.exists(), f'Use a new run/stage directory: {dest}')
    dest.mkdir(parents=True)
    return dest


def config():
    return dict(task_id=TASK, run_id=RUN_ID, input_version=BASE, scope='independent synthetic office tickets, Scheme D only',
                pairs=PAIRS, checkpoint_episode=v7.EPISODES, train_episodes=TRAIN_EPISODES,
                validation_episodes=VAL_EPISODES, test_episodes=TEST_EPISODES, episode_steps=LENGTH,
                test_repeats=TEST_REPEATS, test_seed=NEW_TEST_SEED, test_mask_seed=MASK_SEED,
                train_seeds={str(p):120000+p for _,p in PAIRS}, validation_seeds={str(p):130000+p for _,p in PAIRS},
                gru_seeds=GRU_SEEDS, gru_window=WINDOW, gru_hidden=run.HIDDEN,
                gru_lr=run.LEARNING_RATE, gru_batch=PROFILE.batch_size, gru_epochs=PROFILE.epochs,
                early_stop=asdict(supplement.STOP), variants=[asdict(x) for x in (PLAIN,TASK_AWARE)],
                objective='ordinary MSE; task-aware MSE + inherited routing NLL, coefficient 1',
                scenarios=[asdict(s)|{'key':s.key} for s in SCENARIOS], observations=OBS,
                methods=METHODS, cp_training=False, standard_ppo=False,
                state_metric='nearest frozen CNN prototype of five basic categories; no true age in prediction',
                test_aggregation='same 191 episodes tiled 5 times; 16 conditions; nonzero cases equal weighted per seed',
                environment_changes='none; observation-only redaction',
                numerical_validation='exact baseline forward and data; score checks at atol 1e-12',
                runtime={'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
                         'platform':platform.platform()},
                single_agent=True, independent_validation='separate verification program; not independent native agent')


def inputs():
    return v6.v2.input_data()


def original_records():
    return {m['seed']:m for m in read_json(ARCH/'model_fingerprints.json') if m['method']=='cppo'}


@dataclass
class Frozen:
    seed: int
    path: int
    agent: object
    features: np.ndarray
    policy: object
    route: np.ndarray
    fraction: np.ndarray
    fingerprint: str
    file_hash: str


@torch.no_grad()
def forward_features(agent, features, categories):
    """The original CNN-only feature plus the original category code -> original hybrid actor."""
    labels=baseline.category_codes(np.asarray(categories))
    features=torch.from_numpy(np.asarray(features,dtype=np.float32).reshape(len(labels),-1))
    routes, location, scale=agent.actor(torch.cat((features,labels),dim=1))
    return v6.PolicyTable(routes.probs.numpy(),location.squeeze(-1).numpy(),scale.squeeze(-1).numpy())


def check_frozen(f):
    require(baseline.fingerprint(f.agent)==f.fingerprint, f'Frozen weights or buffers changed: {f.seed}')
    for n in baseline.WEIGHT_MODULES:
        mod=getattr(f.agent,n)
        require(not any(p.requires_grad for p in mod.parameters()) and not any(m.training for m in mod.modules()),
                f'Not frozen/eval: {n}')
    require(digest(Path(original_records()[f.seed]['checkpoint']))==f.file_hash,'Checkpoint file changed')


def load_frozen(pair, signals, labels, *, snapshots=True):
    seed,path=pair
    rec=original_records()[seed]
    file=Path(rec['checkpoint'])
    require((rec['path'],rec['episode'])==(path,3000) and digest(file)==rec['checkpoint_sha256'], 'V7 checkpoint identity changed')
    receipt=next(r for r in read_json(V6/'training_receipt.json') if r['method']=='cppo' and r['seed']==seed and r['path']==path)
    receipt3000=next(r for r in receipt['checkpoints'] if r['episode']==3000)
    require(receipt3000['file_sha256']==rec['checkpoint_sha256'] and receipt3000['model_sha256']==rec['model_sha256'], 'Archive receipts disagree')
    agent=v6.make_agent('cppo',signals,labels,seed)
    require(baseline.fingerprint(agent)==receipt['initial_weight_sha256'],'Original model factory changed')
    require((agent.cfg.lr,agent.max_grad_norm,agent.K_epochs,agent.cfg.minibatch_size)==(.0001,.5,3,8),'Historical PPO config differs')
    saved=torch.load(file,map_location='cpu',weights_only=True)
    for n in baseline.WEIGHT_MODULES:
        getattr(agent,n).load_state_dict(saved[n])
    baseline.freeze(agent)
    optimizer=saved['optimizer']
    rates=[g['lr'] for g in optimizer['param_groups']]
    steps={int(v['step'].item()) for v in optimizer['state'].values()}
    require(rates==rec['archived_lr']==[.0001,.0001,.0003] and steps=={18000},'Historical optimizer mismatch')
    require([len(g['params']) for g in optimizer['param_groups']]==[len(g['params']) for g in agent.optimizer.param_groups], 'Optimizer group sizes differ')
    require(baseline.fingerprint(agent)==rec['model_sha256'],'V7 tensor fingerprint differs')
    if rec['original_v4_v5_sha256'] is not None:
        require(rec['original_v4_v5_sha256']==rec['model_sha256']==receipt['archived_3000_sha256'],'Inherited 3000 prefix fingerprint differs')
    policy=v6.policy_table(agent,signals,labels)
    if snapshots:
        snapshot=file.parent/'monitor_snapshots.npz'
        require(digest(snapshot)==rec['snapshot_sha256'],'Archive forward fingerprint differs')
        data=arrays(snapshot)
        index,=np.flatnonzero(data['episode']==3000)
        for key,value in zip(('probabilities','mean','std'),policy,strict=True):
            np.testing.assert_array_equal(data[key][index],value)
    features=baseline.complete_prototypes(agent)
    joined=forward_features(agent,features,np.arange(len(TICKETS)))
    for a,b in zip(policy,joined,strict=True):
        np.testing.assert_array_equal(a,b)
    route,fraction=v6.greedy(policy)
    f=Frozen(seed,path,agent,features,policy,route,fraction,rec['model_sha256'],rec['checkpoint_sha256'])
    check_frozen(f)
    return f


def check_env():
    oldcheck=read_json(ARCH/'environment_check.json')
    protocol=read_json(ARCH/'protocol.json')
    require(digest(Path(v7.__file__))==protocol['code_sha256'],'V7 code changed')
    for name,sha in protocol['prepared_sha256'].items():
        require(digest(ARCH/name)==sha,'V7 prepared input changed: '+name)
    for name,sha in oldcheck['v6_core_source_hashes'].items():
        require(digest(Path(name))==sha,'V7 core source changed: '+name)
    require(digest(V6/'protocol.json')==oldcheck['v6_protocol_sha256'] and
            digest(V6/'training_receipt.json')==oldcheck['v6_training_receipt_sha256'],'Historical metadata changed')
    require(digest(v6.v2.ARCHIVE/'manifest.json')==oldcheck['v2_manifest_sha256'] and
            digest(v6.v2.ARCHIVE/'prototypes.npz')==oldcheck['prototype_sha256'],'Original prototype archive changed')
    model=dynamics.kernel('D'); oldkernel=oldcheck['scheme_d_kernel']
    for name in ('states','matrix','initial'):
        np.testing.assert_array_equal(getattr(model,name),oldkernel[name])
    require(len(TICKETS)==5 and len(model.states)==15 and len(DESKS)==5 and LENGTH==16,'State/action space changed')
    require(env.specification()==oldcheck['resources'],'Resources or reward changed')
    dynamics.check_kernel(model)
    tr=oldcheck['base_training']; locked=oldcheck['locked_cppo']
    require(tr['seed_pairs']==[list(p) for p in PAIRS] and
            (tr['episode_steps'],tr['interval'],tr['minibatch'],tr['epochs'],tr['ppo']['lr'],tr['ppo']['max_grad_norm'])==(16,8,8,3,.0001,.5)
            and locked==asdict(v6.v5.COMBO_PLAN) and locked['head_lr']==.0003 and locked['split'], 'Historical training settings differ')
    config0,pairs,signals,labels,oldtr,_=inputs()
    for name,sha in oldcheck['v6_trajectory_hashes'].items():
        p=V6/'tracks'/name
        require(digest(p)==sha,'Archived V6 trajectory changed: '+name)
        stored=arrays(p)
        generated=v6.bank(v6.MONITOR_SEED,v6.MONITOR_EPISODES) if name=='monitor.npz' else v6.training_track(int(name[6:-4]))
        for key,value in generated.items(): np.testing.assert_array_equal(value,stored[key])
        if name!='monitor.npz' and int(name[6:-4]) in oldtr:
            for key,value in oldtr[int(name[6:-4])].items(): np.testing.assert_array_equal(value,stored[key][:3000])
    source_hashes={name:digest(Path(name)) for name in oldcheck['v6_core_source_hashes']}
    return oldcheck,model,source_hashes,signals,labels


def phase1(folder):
    dest=new_stage(folder,1)
    locked,model,hashes,signals,labels=check_env()
    write_json(dest/'config.json',config()|{'task_sha256':digest(Path('TASK.md')),'plan_sha256':digest(Path('PLAN.md'))})
    summary=read_json(ARCH/'summary.json')
    for name in ('fresh_test.npz','test_outcomes.npz','per_seed_metrics.csv'):
        require(digest(ARCH/name)==summary['result_sha256'][name],f'V7 test archive changed: {name}')
    test=v7.test_track(); prior=arrays(ARCH/'fresh_test.npz')
    for k,v in test.items(): np.testing.assert_array_equal(v,prior[k])
    raw=arrays(ARCH/'test_outcomes.npz')
    rows=[]; finger=[]
    archived={int(x['seed']):x for x in v7.csv_rows(ARCH/'per_seed_metrics.csv') if x['method']=='cppo'}
    for pair in PAIRS:
        f=load_frozen(pair,signals,labels)
        prefix=f'cppo_{f.seed}__'
        np.testing.assert_array_equal(f.route,raw[prefix+'desk_by_case'])
        np.testing.assert_array_equal(f.fraction,raw[prefix+'fraction_by_case'])
        outcome=v6.deterministic_score(f.policy,test)
        for name,value in outcome._asdict().items(): np.testing.assert_array_equal(value,raw[prefix+name])
        metrics=env.summarize(outcome,test['required'])
        for key in ('reward','route_accuracy','completion','budget_minutes','service_value','capacity_cost'):
            np.testing.assert_allclose(metrics[key],float(archived[f.seed][key]),rtol=0,atol=1e-12)
        # All six methods execute the no-missing branch without even consulting a compensator.
        cats=test['category'][:2]; ref=reference(f,cats,test['required'][:2]); empty=np.zeros(cats.shape,dtype=bool)
        for obs in OBS:
            for name in METHODS:
                pred=simulate(f,cats,test['required'][:2],empty,obs,name,ref)
                for key in FIELDS: np.testing.assert_array_equal(pred[key],ref[key])
        check_frozen(f)
        rows.append({'seed':f.seed,'path':f.path,'steps':outcome.reward.size,'archived_reward':float(archived[f.seed]['reward']),
                     'replay_reward':metrics['reward'],'route_accuracy':metrics['route_accuracy'],
                     'completion':metrics['completion'],'mean_budget':metrics['budget_minutes'],
                     'forward_bitwise':True,'zero_mask_bitwise':True})
        finger.append({'seed':f.seed,'path':f.path,'episode':3000,'file_sha256':f.file_hash,
                       'model_sha256_before':f.fingerprint,'model_sha256_after':baseline.fingerprint(f.agent),
                       'feature_shape':list(f.features.shape),'archived_rates':[.0001,.0001,.0003],'adam_steps':18000,
                       'all_modules_frozen':True})
    write_csv(dest/'v7_reproduction.csv',rows)
    write_json(dest/'model_fingerprints.json',finger)
    write_json(dest/'environment_check.json',{'base':BASE,'source_count':len(hashes),'core_source_sha256':hashes,
               'v6_replayed_trajectory_files':list(locked['v6_trajectory_hashes']),
               'kernel':{'states':model.states.tolist(),'matrix':model.matrix.tolist(),'initial':model.initial.tolist()},
               'resources':env.specification(),'historical_training':locked['base_training'],
               'locked_cppo':locked['locked_cppo'],'prototype_sha256':locked['prototype_sha256'],
               'original_test_sha256':digest(ARCH/'fresh_test.npz'),'original_test_steps':int(test['category'].size),
               'model_count':len(finger),'core_unchanged':True,'original_test_bitwise':True,'zero_mask_bitwise':True})
    print('Stage 1: 18 core sources, 6 V6 tracks, 5 frozen checkpoints and 81920 original decisions replayed.',flush=True)


def new_track(seed, count, training=False):
    model=dynamics.kernel('D')
    if training:
        track=v6.training_track(seed,episodes=count)
        phase=v6.v2.cadence.PHASE
        rng=np.random.default_rng([seed,phase,1])
        states=np.concatenate([dynamics.sample_states(model,rng,phase,LENGTH) for _ in range((count+phase-1)//phase)])[:count]
    else:
        track=v6.bank(seed,count)
        states=dynamics.sample_states(model,[seed,41027,6],count,LENGTH)
    np.testing.assert_array_equal(model.category[states],track['category'])
    np.testing.assert_array_equal(model.states[states,1],track['age'])
    return track|{'markov_state':states}


def build_dataset(dest):
    d={}; provenance={}; seen=set()
    used=set(read_json(ARCH/'environment_check.json')['previous_seeds_checked'])|{v7.TEST_SEED,*run.SEEDS}
    def add(prefix, seed, count, train=False):
        require(seed not in used,'Split seed reused')
        used.add(seed)
        track=new_track(seed,count,train)
        for s,req in zip(track['markov_state'],track['required'],strict=True):
            key=(s.tobytes(),req.tobytes());require(key not in seen,'Exact state/demand episode repeated across banks');seen.add(key)
        for k,value in track.items(): d[f'{prefix}_{k}']=value
        shape=(count*TEST_REPEATS,LENGTH) if prefix=='test' else (count,LENGTH)
        entropy=[MASK_SEED] if prefix=='test' else [seed,3042]
        mask,keys=old.masks_for(shape, entropy)
        d[prefix+'_mask']=mask
        provenance[prefix]={'seed':seed,'episodes':count,'training_generator':train,'mask_entropy':keys,
                            'mask_schedule_repeats':TEST_REPEATS if prefix=='test' else 1}
    for _,path in PAIRS:
        add(f'train_{path}',120000+path,TRAIN_EPISODES,True)
        add(f'validation_{path}',130000+path,VAL_EPISODES)
    add('test',NEW_TEST_SEED,TEST_EPISODES)
    np.savez_compressed(dest/'trajectories_and_masks.npz',**d)
    write_json(dest/'split_provenance.json',provenance)
    return d


def test_bank(data):
    cats=np.tile(data['test_category'],(TEST_REPEATS,1))
    required=np.tile(data['test_required'],(TEST_REPEATS,1))
    sw=np.tile(data['test_switched'],(TEST_REPEATS,1))
    return cats,required,sw,data['test_mask']


def reference(f,cats,demand):
    action=f.route[cats].astype(np.uint8); fraction=f.fraction[cats].astype(np.float32)
    reward=env.process(cats,demand,action,fraction).reward
    return {'action':action,'fraction':fraction,'state_pred':cats.astype(np.uint8),
            'p_correct':f.policy.probabilities[cats,CORRECT_DESK[cats]],
            'mse':np.zeros(cats.shape,dtype=np.float32),'reward':reward}


def posterior(cats,mask):
    # The only class data passed to the filter is the redacted causal history.
    model=dynamics.kernel('D')
    ep,t=np.nonzero(mask)
    visible=np.where(mask,-1,cats.astype(np.int16))
    past=old.visible_history(visible,ep,t)
    return old.markov_posterior(past,t,transition=model.matrix,clock_prior=model.clock_prior(LENGTH))


def missing_features(visible,method,f,model=None,post=None):
    mask=visible.missing
    if method=='zero': return visible.values[mask]
    if method=='locf': return last_observed(visible)[mask]
    if method in ('gru','task_gru'):
        return complete_with_gru(visible,model,WINDOW)[mask]
    if method=='markov': return (post@f.features).astype(np.float32)
    raise ValueError(method)


def nearest(features,prototypes):
    return np.square(features[:,None,:]-prototypes[None,:,:]).mean(axis=2).argmin(axis=1).astype(np.uint8)


def simulate(f,cats,demand,mask,observation,method,ref,model=None,post=None):
    result={k:v.copy() for k,v in ref.items()}
    if method=='full' or not mask.any(): return result
    target=f.features[cats]
    visible=observe(target,mask)
    # Zero category code at the current missing step for complete missing.
    available=np.full(int(mask.sum()),-1,dtype=np.int64) if observation=='complete' else cats[mask]
    features=missing_features(visible,method,f,model,post)
    pol=forward_features(f.agent,features,available)
    route,fraction=v6.greedy(pol)
    require(np.all(np.isfinite(fraction)&(fraction>=0)&(fraction<=1)),'Illegal restored decision')
    result['action'][mask]=route
    result['fraction'][mask]=fraction
    result['state_pred'][mask]=nearest(features,f.features)
    result['mse'][mask]=np.square(features-target[mask]).mean(axis=1)
    result['p_correct'][mask]=pol.probabilities[np.arange(len(route)),CORRECT_DESK[cats[mask]]]
    result['reward'][mask]=env.process(cats[mask],demand[mask],route,fraction).reward
    # All unmasked values come from the exact complete-observation reference.
    return result


def scopes(mask,switched):
    initial=np.zeros(mask.shape,dtype=bool);initial[:,0]=True
    return {'all':np.ones(mask.shape,dtype=bool),'missing':mask,'observed':~mask,
            'switch':switched,'missing_switch':mask&switched,'missing_stay':mask&~switched&~initial,
            'missing_initial':mask&initial}


@lru_cache(maxsize=1)
def theory_rows():
    return optimum()


def measure(identity,cats,demand,switched,mask,trace):
    action,frac=trace['action'],trace['fraction']
    score=env.process(cats,demand,action,frac)
    np.testing.assert_array_equal(trace['reward'],score.reward)
    fixed=env.process(cats,demand,action,env.DEFAULT_FRACTIONS[action])
    opt=theory_rows(); opt_minutes=np.array([x['optimum_minutes'] for x in opt]); optimal_reward=np.array([x['optimum_reward'] for x in opt])
    low,high=env.BUDGET_WINDOWS[CORRECT_DESK].T
    optimal_fraction=(opt_minutes-low)/(high-low)
    theory=env.process(cats,demand,CORRECT_DESK[cats],optimal_fraction[cats])
    expected=np.empty(cats.shape,dtype=np.float64)
    for i in range(len(TICKETS)):
        for d in range(len(DESKS)):
            selected=(cats==i)&(action==d)
            if selected.any(): expected[selected]=expected_reward(i,d,score.budget[selected])
    gap=np.abs(score.budget-opt_minutes[cats])
    for label,sel in scopes(mask,switched).items():
        if not sel.any(): continue
        correct=sel&score.routed
        yield identity|{'subset':label,'n':int(sel.sum()),'correct_n':int(correct.sum()),
                'state_accuracy':float((trace['state_pred'][sel]==cats[sel]).mean()),
                'route_accuracy':float(score.routed[sel].mean()),'completion':float(score.complete[sel].mean()),
                'reward':float(score.reward[sel].mean()),'fixed_reward':float(fixed.reward[sel].mean()),
                'budget_only_gain':float((score.reward[sel]-fixed.reward[sel]).mean()),
                'budget_minutes':float(score.budget[sel].mean()),
                'parameter_abs_gap_minutes_correct':float(gap[correct].mean()) if correct.any() else None,
                'theory_gap_realized':float((theory.reward[sel]-score.reward[sel]).mean()),
                'theory_gap_expected':float((optimal_reward[cats[sel]]-expected[sel]).mean()),
                'feature_mse':float(trace['mse'][sel].mean()),'p_correct':float(trace['p_correct'][sel].mean(dtype=np.float64))}


def evaluate(folder,dest,data,which,fit_root=None):
    cats,demand,sw,masks=test_bank(data); offsets=np.r_[0,np.cumsum(masks.sum(axis=(1,2)))]
    _,_,signals,labels,_,_=inputs()
    rawdir=dest/'raw'; rawdir.mkdir()
    rows=[]
    posts=[posterior(cats,m) if m.any() else np.empty((0,len(TICKETS))) for m in masks] if fit_root else None
    if posts is not None:
        np.savez_compressed(dest/'analytic_posterior.npz',offsets=offsets,posterior=np.concatenate(posts,axis=0))
    for pair in PAIRS:
        f=load_frozen(pair,signals,labels); ref=reference(f,cats,demand)
        if fit_root is None: np.savez_compressed(rawdir/f'seed-{f.seed}-reference.npz',**ref)
        models={}
        if fit_root is not None:
            common,_=objective.frozen_gru(fit_root/f'seed-{f.seed}'/'shared'/'gru.pt',PLAIN)
            models['gru']=common
        for obs in OBS:
            if fit_root is not None: models['task_gru']=objective.frozen_gru(fit_root/f'seed-{f.seed}'/obs/'task_gru.pt',TASK_AWARE)[0]
            values={k:np.empty((len(which),int(offsets[-1])),dtype=ref[k].dtype) for k in FIELDS}
            for ix,(scenario,mask) in enumerate(zip(SCENARIOS,masks,strict=True)):
                identity={'seed':f.seed,'path':f.path,'observation':obs,'scenario':scenario.key,
                          'mode':scenario.mode,'rate':scenario.rate,'block':scenario.block,'missing_n':int(mask.sum()),'test_n':mask.size}
                for method in (('full',*which) if fit_root is None else which):
                    result=simulate(f,cats,demand,mask,obs,method,ref,models.get(method),None if posts is None else posts[ix])
                    if method!='full':
                        j=which.index(method); part=slice(int(offsets[ix]),int(offsets[ix+1]))
                        for key in FIELDS: values[key][j,part]=result[key][mask]
                    rows.extend(measure(identity|{'method':method},cats,demand,sw,mask,result))
            np.savez_compressed(rawdir/f'seed-{f.seed}-{obs}.npz',methods=np.array(which),offsets=offsets,**values)
        check_frozen(f)
        print(f'Evaluated seed={f.seed}: {which}',flush=True)
        budget()
    write_csv(dest/'metrics.csv',rows)


def phase2(folder):
    dest=new_stage(folder,2); data=build_dataset(dest)
    evaluate(folder,dest,data,BASE_METHODS)
    print('Stage 2: fixed shared trajectories and both observation regimes; full/zero/LOCF.',flush=True)


def train_grus(folder,dest,data):
    fit_root=dest/'weights'; fit_root.mkdir(); all_logs=[]; selections=[]; fingerprints=[]
    _,_,signals,labels,_,_=inputs()
    for i,pair in enumerate(PAIRS):
        f=load_frozen(pair,signals,labels); basehash=f.fingerprint
        splits=[(data[f'{split}_{f.path}_category'],data[f'{split}_{f.path}_mask']) for split in ('train','validation')]
        train,val=[run.missing_examples(f.features[cats],masks,WINDOW) for cats,masks in splits]
        for obs,variant in (('shared',PLAIN),('partial',TASK_AWARE),('complete',TASK_AWARE)):
            target=fit_root/f'seed-{f.seed}'/obs; target.mkdir(parents=True)
            losses=None if obs=='shared' else tuple(objective.classification_loss(f.agent.actor,cats,masks,hide_category=obs=='complete') for cats,masks in splits)
            t=time.perf_counter()
            # Original fitting routine; only substitute the five requested paired initialization seeds.
            with patch.object(run,'SEEDS',GRU_SEEDS):
                model,logs=run.fit_gru(variant,train,val,PROFILE,i,target,stop=supplement.STOP,task_losses=losses)
            logs=list(objective.curves(obs,logs)); write_csv(target/'training.csv',logs); all_logs.extend(logs)
            selected=int(logs[-1]['selected_epoch']); best=next(x for x in logs if x['epoch']==selected)
            selections.append({'seed':f.seed,'path':f.path,'observation':obs,'variant':variant.key,'selected_epoch':selected,
                    'epochs':len(logs),'validation_loss':best['validation_loss'],'validation_mse':best['validation_mse'],
                    'validation_task_loss':best['validation_task_loss'],'stop_reason':logs[-1]['stop_reason'],
                    'checkpoint':str(target/f'{variant.key}.pt'),'checkpoint_sha256':digest(target/f'{variant.key}.pt'),
                    'seconds':time.perf_counter()-t})
            check_frozen(f)
            print(f'GRU {f.seed} {obs}: {len(logs)} epochs; selected {selected}; val={best["validation_loss"]:.6f}',flush=True)
            budget()
        fingerprints.append({'seed':f.seed,'path':f.path,'before':basehash,'after':baseline.fingerprint(f.agent),'unchanged':True})
    write_csv(dest/'training.csv',all_logs);write_csv(dest/'selected_validation.csv',selections)
    write_json(dest/'frozen_after_training.json',fingerprints)
    return fit_root


def phase3(folder):
    dest=new_stage(folder,3); data=arrays(folder/'stage2'/'trajectories_and_masks.npz')
    fit_root=train_grus(folder,dest,data)
    evaluate(folder,dest,data,GRU_METHODS,fit_root=fit_root)
    print('Stage 3: 15 GRU fits, same masks, analytical reference; no CPPO updates.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('phase1','phase2','phase3'));p.add_argument('run',type=Path)
    a=p.parse_args();v6.v5.v4.setup_torch();globals()[a.stage](a.run)

if __name__=='__main__': main()
