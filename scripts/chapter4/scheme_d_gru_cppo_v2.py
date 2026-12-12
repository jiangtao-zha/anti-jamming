"""V2 office-only, paired GRU-CPPO trainability experiment on the exact V1/V7 inputs.

The environment and history/missing functions are imported unchanged. The only
intervention across the three *additional* fits is the requires_grad scope.
"""
import argparse
import csv
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from scripts import office_hybrid_resources as env, office_scheme_d_hybrid_v6 as v6, office_scheme_d_hybrid_v7 as v7
from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.benchmark_ticket_routing import LENGTH, TICKETS, DESKS, CORRECT_DESK, write_csv
from scripts.audit_chapter3_synthetic_actions import squash_unit
from scripts.train_synthetic_office_ppo import gae
from scripts.chapter4 import baseline, observation_objective as objective
from scripts.chapter4 import scheme_d_gru_cppo_v1 as v1
from scripts.chapter4.missing import observe, history

BASE='67025a5effd09e66312a78856a61b63bd1513bbd'
TASK='CH4-D-GRU-CPPO-V2'
RUN_ID='chapter4-scheme-d-gru-cppo-v2'
OLD=Path('results/workflow/chapter4-scheme-d-gru-cppo-v1')
PAIRS=v1.PAIRS; OBS=v1.OBS; SCENARIOS=v1.SCENARIOS
MODES=('A','B','C')
METHODS=('full','zero','locf','gru','markov','A0',*MODES)
GROUPS=('gru','feature','actor_shared','route_head','mean_head','scale_head','critic')
ALLOW={'A':('gru',),'B':('gru','route_head','mean_head','scale_head','critic'),'C':GROUPS}
LR={g:(.002 if g=='gru' else .0003 if g in ('mean_head','scale_head') else .0001) for g in GROUPS}
PASSES=4; BATCH=256; PPO_EPOCHS=3; EPROLL=BATCH//LENGTH
TRAIN_EPISODES=100; VAL_EPISODES=80; TEST_EPISODES=191; TEST_REPEATS=v1.TEST_REPEATS
ROLLOUTS=PASSES*len(SCENARIOS)*TRAIN_EPISODES//EPROLL
VALIDATE_EVERY=50; CHECKPOINTS=tuple(range(0,ROLLOUTS+1,VALIDATE_EVERY))
TEST_SEED=240001; TEST_MASK_SEED=250001; SCHEDULE_SEED=260001
RAW_FIELDS=('action','latent','fraction','reward','value','mean','std','cdf_low','cdf_high')
UPDATE_FIELDS=('rollout','ppo_epoch','loss','actor_loss','value_loss','entropy','kl','preclip','ratio_error')
V_FIELDS=('action','fraction','reward')


def rows(path):
    with path.open(newline='',encoding='utf-8') as h:return list(csv.DictReader(h))


def budget():
    state=read_json(Path('FEEDBACK.json'))
    if state['run_id']==RUN_ID and not state.get('block_reason') and not state.get('acceptance'):
        require(time.time()-state['started_at'] < state['wall_budget_seconds'],'Wall budget exhausted')


def subjects(folder):
    return {str(p):digest(p) for p in sorted(folder.rglob('*')) if p.is_file() and p.name!='verification.json'}


def gate(folder,n):
    ev=read_json(folder/f'stage{n}'/'verification.json')
    require(ev['verdict']=='PASS' and ev['stage']==n and ev['input_version']==BASE,f'Stage {n} not passed')
    for p,h in ev['subjects'].items():require(digest(Path(p))==h,f'Stale stage {n}: {p}')
    return ev


def new_stage(folder,n):
    budget()
    if n>1:gate(folder,n-1)
    dest=folder/f'stage{n}';require(not dest.exists(),f'Nonempty stage {dest}');dest.mkdir(parents=True);return dest


def configuration():
    return {'task_id':TASK,'run_id':RUN_ID,'input_version':BASE,'scope':'independent synthetic office tickets, Scheme D only',
        'pairs':PAIRS,'observations':OBS,'scenarios':[{'key':x.key,'mode':x.mode,'rate':x.rate,'block':x.block} for x in SCENARIOS],
        'modes':ALLOW,'learning_rates':LR,'gru_window':v1.WINDOW,'gru_hidden':32,'gru_historical_max_epochs':48,
        'batch':BATCH,'episodes_per_rollout':EPROLL,'ppo_epochs':PPO_EPOCHS,'passes':PASSES,'rollouts':ROLLOUTS,
        'steps_per_fit':ROLLOUTS*BATCH,'adam_steps_per_fit':ROLLOUTS*PPO_EPOCHS,'validation_updates':CHECKPOINTS,
        'train_episodes':TRAIN_EPISODES,'validation_episodes':VAL_EPISODES,'test_episodes':TEST_EPISODES,'test_repeats':TEST_REPEATS,
        'train_seeds':{str(p):220000+p for _,p in PAIRS},'validation_seeds':{str(p):230000+p for _,p in PAIRS},
        'test_seed':TEST_SEED,'test_mask_seed':TEST_MASK_SEED,'schedule_seed':SCHEDULE_SEED,
        'objective':'V7 split clipped PPO, original reward and GAE, value clipping, discrete entropy; no added reward/supervision',
        'gamma':.99,'gae_lambda':.95,'clip':.2,'entropy_coef':.01,'value_clip_eps':.2,'grad_clip':.5,
        'selection':'max validation mean reward over 15 nonzero scenarios (all positions), earliest tie; 0 checkpoint included',
        'normalization':'eval for all; running buffers fixed; only C affine parameters trainable',
        'A0':'V1 archived task GRU + V7 CPPO untouched; A/B/C same A0 weights initially',
        'single_agent':True,'no_search':True,'task_sha256':digest(Path('TASK.md')),'plan_sha256':digest(Path('PLAN.md'))}


def sha_tensors(named):
    h=hashlib.sha256()
    for name,t in sorted(named):
        a=t.detach().cpu().contiguous().numpy();h.update(name.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def fingerprints(model):
    return {k:{'parameters':sha_tensors(m.named_parameters()),'buffers':sha_tensors(m.named_buffers()),
               'count':sum(p.numel() for p in m.parameters())} for k,m in model.groups().items()}


def snapshot(model):
    return {k:[p.detach().cpu().clone() for p in m.parameters()] for k,m in model.groups().items()}


def l2_changes(model,before):
    return {k:math.sqrt(sum(float((p.detach().cpu().double()-q.double()).square().sum()) for p,q in zip(m.parameters(),before[k],strict=True))) for k,m in model.groups().items()}


def verify_scope(model,initial):
    actual=fingerprints(model)
    for k,m in model.groups().items():
        require(not any(x.training for x in m.modules()),'Implicit train-mode state update: '+k)
        require(all(p.requires_grad==(k in ALLOW[model.mode]) for p in m.parameters()),'Trainability mismatch: '+k)
        require(actual[k]['buffers']==initial[k]['buffers'],'Normalization or other buffer changed: '+k)
        if k not in ALLOW[model.mode]:require(actual[k]['parameters']==initial[k]['parameters'],'Frozen module changed: '+k)
    return actual


@dataclass
class Joint:
    seed:int
    path:int
    obs:str
    mode:str
    agent:object
    gru:nn.Module
    signals:np.ndarray
    labels:np.ndarray
    source:dict

    def groups(self):
        a=self.agent.actor
        return dict(zip(GROUPS,(self.gru,self.agent.feature_extractor,a.shared,a.discrete_head,a.continuous_mean_head,a.continuous_log_std_head,self.agent.critic),strict=True))

    def configure(self):
        for k,m in self.groups().items():m.eval().requires_grad_(k in ALLOW[self.mode])

    def optimizer(self):
        return torch.optim.Adam([{'params':list(self.groups()[k].parameters()),'lr':LR[k],'name':k} for k in ALLOW[self.mode]])

    def feature_table(self):
        return self.agent.feature_extractor(torch.from_numpy(self.signals))

    def forward(self,b):
        table=self.feature_table()
        # b contains only redacted signal/label codes and causal history.
        feats=b.signal@table
        ix=torch.nonzero(b.missing,as_tuple=True)[0]
        if ix.numel():
            hist=b.history[ix];x=torch.cat((hist[...,:len(TICKETS)]@table,hist[...,len(TICKETS):]),dim=-1)
            restored=self.gru(x,b.available[ix]);feats=feats.index_copy(0,ix,restored)
        embed=torch.cat((feats,b.labels),dim=1)
        d,mean,std=self.agent.actor(embed)
        return d,Normal(mean.squeeze(-1),std.squeeze(-1)),self.agent.critic(embed).squeeze(-1)


def initial_model(pair,obs,mode,signals,labels):
    seed,path=pair;f=v1.load_frozen(pair,signals,labels);file=OLD/'stage3'/'weights'/f'seed-{seed}'/obs/'task_gru.pt'
    rec,=[r for r in rows(OLD/'stage3'/'selected_validation.csv') if int(r['seed'])==seed and r['observation']==obs]
    require(digest(file)==rec['checkpoint_sha256'],'V1 GRU file fingerprint differs')
    gru,epoch=objective.frozen_gru(file,v1.TASK_AWARE);require(epoch==int(rec['selected_epoch']),'V1 GRU epoch differs')
    m=Joint(seed,path,obs,mode,f.agent,gru,signals,labels,{'cppo_file_sha256':f.file_hash,'cppo_tensor_sha256':f.fingerprint,
       'gru_file':str(file),'gru_file_sha256':digest(file),'gru_epoch':epoch});m.configure();return m


@dataclass
class Inputs:
    signal:torch.Tensor
    labels:torch.Tensor
    history:torch.Tensor
    available:torch.Tensor
    missing:torch.Tensor

    def take(self,ep):
        ep=torch.as_tensor(ep,dtype=torch.long);dim=len(TICKETS);w=v1.WINDOW+1
        return Inputs(self.signal[ep].reshape(-1,dim),self.labels[ep].reshape(-1,dim),
            self.history[ep].reshape(-1,w,dim+2),self.available[ep].reshape(-1),self.missing[ep].reshape(-1))


def make_inputs(cats,mask,obs):
    # Exact original V1 observation/history mechanics applied to indicator
    # vectors; the differentiable current CNN table replaces the indicators.
    codes=np.eye(len(TICKETS),dtype=np.float32)[cats]
    visible=observe(codes,mask);ep,t=np.indices(mask.shape)
    h,available=history(visible,v1.WINDOW,ep.ravel(),t.ravel())
    return Inputs(torch.from_numpy(visible.values),torch.from_numpy(codes if obs=='partial' else visible.values.copy()),
        h.reshape(*mask.shape,v1.WINDOW+1,len(TICKETS)+2),available.reshape(mask.shape),torch.from_numpy(mask.copy()))


@torch.no_grad()
def view(model):
    table=baseline.complete_prototypes(model.agent)
    policy=v6.policy_table(model.agent,model.signals,model.labels);route,frac=v6.greedy(policy)
    return SimpleNamespace(agent=model.agent,features=table,policy=policy,route=route,fraction=frac,seed=model.seed,path=model.path)


def save_model(model,path,update,initial,delta):
    # Only store trainable groups, overlay on exact inherited V7+V1 artifacts.
    payload={'meta':{'seed':model.seed,'path':model.path,'observation':model.obs,'mode':model.mode,'update':update,
        'source':model.source,'initial':initial,'fingerprints':fingerprints(model),'delta_l2':delta},
        'groups':{k:model.groups()[k].state_dict() for k in ALLOW[model.mode]}}
    torch.save(payload,path)


def reload_model(file,pair,obs,mode,signals,labels):
    model=initial_model(pair,obs,mode,signals,labels);saved=torch.load(file,weights_only=True,map_location='cpu');meta=saved['meta']
    require((meta['seed'],meta['path'],meta['observation'],meta['mode'])==(*pair,obs,mode),'Checkpoint identity mismatch')
    require(meta['initial']==fingerprints(model) and meta['source']==model.source,'Wrong initialization of saved joint model')
    require(set(saved['groups'])==set(ALLOW[mode]),'Unapproved checkpoint group')
    for k,state in saved['groups'].items():model.groups()[k].load_state_dict(state)
    require(fingerprints(model)==meta['fingerprints'],'Reloaded tensor hash mismatch')
    verify_scope(model,meta['initial']);return model,meta


def parity(model,cats,demand,mask):
    f=view(model);ref=v1.reference(f,cats,demand);x=make_inputs(cats,mask,model.obs);b=x.take(np.arange(len(cats)))
    with torch.no_grad():
        d,normal,value=model.forward(b);action=d.probs.argmax(-1).numpy().reshape(cats.shape);frac=squash_unit(normal.loc).numpy().reshape(cats.shape)
        result=v1.simulate(f,cats,demand,mask,model.obs,'task_gru',ref,model.gru)
        np.testing.assert_array_equal(action,result['action']);np.testing.assert_allclose(frac,result['fraction'],rtol=0,atol=2e-6)
        # Reconstructed differentiable history matches the original numeric feature history exactly.
        ep,t=np.nonzero(mask);h0,ok0=history(observe(f.features[cats],mask),v1.WINDOW,ep,t)
        hist=b.history[b.missing];hc=torch.cat((hist[...,:len(TICKETS)]@model.feature_table(),hist[...,len(TICKETS):]),dim=-1)
        torch.testing.assert_close(hc,h0,rtol=0,atol=0);torch.testing.assert_close(b.available[b.missing],ok0,rtol=0,atol=0)
    return float(np.max(np.abs(frac-result['fraction'])))


def phase1(folder):
    dest=new_stage(folder,1);preflight=read_json(folder/'v1_replay.json');require(preflight['verdict']=='PASS','V1 original replay absent')
    require(digest(OLD/'scientific_acceptance.json')==preflight['v1_acceptance_sha256'],'V1 science fingerprint changed')
    locked,kernel,hashes,signals,labels=v1.check_env();prior=read_json(OLD/'stage1'/'environment_check.json')
    require(hashes==prior['core_source_sha256'] and len(hashes)==18,'V1 core hashes changed')
    for n in ('states','matrix','initial'):np.testing.assert_array_equal(getattr(kernel,n),prior['kernel'][n])
    cfg=configuration();write_json(dest/'config.json',cfg)
    require((ROLLOUTS,BATCH,PPO_EPOCHS,len(SCENARIOS))==(400,256,3,16),'Budget differs from plan')
    write_json(folder/'plan_check.json',{'task_id':TASK,'run_id':RUN_ID,'input_version':BASE,'verdict':'PASS','native_independent_agent':False,
        'subjects':{'TASK.md':cfg['task_sha256'],'PLAN.md':cfg['plan_sha256']},'checks':['old V1 four-stage replay passed','3 equal fixed-budget fits per seed/observation','no test generation before selection','same new PPO objective and explicit trainability/buffers','five seed pairs and every 16 scenario retained']})
    data=v1.arrays(OLD/'stage2'/'trajectories_and_masks.npz');cats,demand,_,masks=v1.test_bank(data);records=[]
    for pair in PAIRS:
        for obs in OBS:
            m=initial_model(pair,obs,'A',signals,labels);initial=fingerprints(m);errors=[]
            for case in (0,2,10,15):errors.append(parity(m,cats[:EPROLL],demand[:EPROLL],masks[case,:EPROLL]))
            for mode in MODES:
                m.mode=mode;m.configure();verify_scope(m,initial)
            # Changing all hidden categories must not change complete-missing inputs.
            mask=masks[-1,:EPROLL];c=cats[:EPROLL].copy();altered=c.copy();altered[mask]=(altered[mask]+1)%len(TICKETS)
            a,b=make_inputs(c,mask,'complete'),make_inputs(altered,mask,'complete')
            for x,y in zip(vars(a).values(),vars(b).values(),strict=True):torch.testing.assert_close(x,y,rtol=0,atol=0)
            records.append({'seed':pair[0],'path':pair[1],'observation':obs,'source':m.source,'initial':initial,'adapter_max_fraction_error':max(errors),
                            'all_modes_same_initial':True,'history_input_exact':True})
    write_json(dest/'initial_fingerprints.json',records)
    write_json(dest/'environment_check.json',{'base':BASE,'core_source_sha256':hashes,'count':len(hashes),'kernel':prior['kernel'],'resources':env.specification(),
        'v1_replay_sha256':digest(folder/'v1_replay.json'),'v1_config_sha256':digest(OLD/'stage1'/'config.json'),'v1_gru_task_files':10,'v7_checkpoint_count':5})
    print('Stage1: V1 original evidence, 18 environment sources, 10 paired initial models and differentiable history interface checked.',flush=True)


def train_data(dest):
    arrays={};prov={};seen=set()
    for _,path in PAIRS:
        for split,n,base in [('train',TRAIN_EPISODES,220000),('validation',VAL_EPISODES,230000)]:
            prefix=f'{split}_{path}';seed=base+path;track=v1.new_track(seed,n,split=='train')
            for st,req in zip(track['markov_state'],track['required'],strict=True):
                k=(st.tobytes(),req.tobytes());require(k not in seen,'Duplicate state/demand trajectory across cuts');seen.add(k)
            mask,keys=v1.old.masks_for((n,LENGTH),[seed,3042]);arrays.update({prefix+'_'+k:v for k,v in track.items()});arrays[prefix+'_mask']=mask
            prov[prefix]={'seed':seed,'episodes':n,'training_generator':split=='train','mask_entropy':keys}
    np.savez_compressed(dest/'trajectories_and_masks.npz',**arrays);write_json(dest/'split_provenance.json',prov)
    return arrays


def schedule(pair):
    seed,path=pair;rng=np.random.default_rng([seed,path,SCHEDULE_SEED]);n=TRAIN_EPISODES*len(SCENARIOS)
    order=np.concatenate([rng.permutation(n) for _ in range(PASSES)]).reshape(ROLLOUTS,EPROLL).astype(np.int32)
    return {'order':order,'draw':rng.random((ROLLOUTS,BATCH),dtype=np.float32),'noise':rng.standard_normal((ROLLOUTS,BATCH),dtype=np.float32)}


def train_arrays(data,path):
    prefix=f'train_{path}_';cats=np.tile(data[prefix+'category'],(len(SCENARIOS),1));req=np.tile(data[prefix+'required'],(len(SCENARIOS),1));done=np.tile(data[prefix+'terminal'],(len(SCENARIOS),1))
    return cats,req,done,data[prefix+'mask'].reshape(-1,LENGTH)


def val_arrays(data,path):
    p=f'validation_{path}_';return data[p+'category'],data[p+'required'],data[p+'mask']


@torch.no_grad()
def rollout(model,b,cat,req,draw,noise):
    d,n,value=model.forward(b);cdf=d.probs.cumsum(-1);draw=torch.from_numpy(draw);noise=torch.from_numpy(noise)
    action=(cdf<draw[:,None]).sum(-1).clamp(max=len(DESKS)-1);latent=n.loc+n.scale*noise;frac=squash_unit(latent)
    ix=torch.arange(len(action));lo=torch.where(action>0,cdf[ix,(action-1).clamp(min=0)],0.);hi=cdf[ix,action]
    score=env.process(cat,req,action.numpy(),frac.numpy());raw={'action':action.numpy().astype(np.uint8),'latent':latent.numpy(),'fraction':frac.numpy(),
          'reward':score.reward,'value':value.numpy(),'mean':n.loc.numpy(),'std':n.scale.numpy(),'cdf_low':lo.numpy(),'cdf_high':hi.numpy()}
    act=SimpleNamespace(action=action,latent=latent,value=value,route_score=d.log_prob(action),normal_score=n.log_prob(latent),logits=d.logits,mean=n.loc,std=n.scale)
    return raw,act,score


def loss_for(model,b,act,advantages,returns):
    d,n,pred=model.forward(b);a=model.agent
    rd=d.log_prob(act.action)-act.route_score;rc=n.log_prob(act.latent)-act.normal_score
    entropy=d.entropy().mean();actor=v6.v5.v4.split_actor_loss(rd,rc,advantages,a.eps_clip)-a.entropy_coef*entropy
    clipped=act.value+(pred-act.value).clamp(-a.value_clip_eps,a.value_clip_eps);value=(pred-returns).square().mean()
    if a.value_clip:value=torch.maximum(value,(clipped-returns).square().mean())
    with torch.no_grad():kl=v6.v5.policy_kl(act.logits,act.mean,act.std,d,n);ratio=torch.stack((rd,rc)).expm1().abs().max()
    return actor+.5*value,actor,value,entropy,kl,ratio


def returns_for(model,act,reward,done):
    a=model.agent;adv=gae(torch.as_tensor(reward,dtype=act.value.dtype),act.value,torch.as_tensor(done),act.value.new_tensor(0.),a.gamma,a.gae_lambda)
    return (adv-adv.mean())/(adv.std()+1e-8),adv+act.value


def gradients(model):
    return [math.sqrt(sum(float(p.grad.detach().square().sum()) for p in m.parameters() if p.grad is not None)) for m in model.groups().values()]


def validation(model,bank):
    cats,req,masks=bank;f=view(model);ref=v1.reference(f,cats,req);records={k:np.empty((len(masks),*cats.shape),dtype=ref[k].dtype) for k in V_FIELDS};allrows=[]
    for i,(case,mask) in enumerate(zip(SCENARIOS,masks,strict=True)):
        tr=v1.simulate(f,cats,req,mask,model.obs,'task_gru',ref,model.gru)
        for k in V_FIELDS:records[k][i]=tr[k]
        out=env.process(cats,req,tr['action'],tr['fraction']);fixed=env.process(cats,req,tr['action'],env.DEFAULT_FRACTIONS[tr['action']]);allrows.append({'scenario':case.key,'reward':float(out.reward.mean()),'route_accuracy':float(out.routed.mean()),'completion':float(out.complete.mean()),'budget_only_gain':float((out.reward-fixed.reward).mean())})
    metrics={f'nonzero_{k}':float(np.mean([r[k] for r in allrows[1:]])) for k in ('reward','route_accuracy','completion','budget_only_gain')}
    metrics.update({f'full_{k}':allrows[0][k] for k in ('reward','route_accuracy','completion','budget_only_gain')})
    return records,metrics,allrows


def fit_dir(dest,seed,obs,mode):return dest/'fits'/f'seed-{seed}'/obs/mode


def fit(model,train,sched,val,dest,initial):
    dest.mkdir(parents=True);before=snapshot(model);require(fingerprints(model)==initial,'Initial group tensors not paired')
    require((model.agent.gamma,model.agent.gae_lambda,model.agent.eps_clip,model.agent.entropy_coef,model.agent.value_clip_eps,model.agent.max_grad_norm)==(.99,.95,.2,.01,.2,.5),'Historical PPO coefficients changed')
    optimizer=model.optimizer();params=[p for g in optimizer.param_groups for p in g['params']];trainable=sum(p.numel() for p in params)
    cats,req,done,mask,inputs=train
    raw={k:np.empty((ROLLOUTS,BATCH),dtype=np.uint8 if k=='action' else np.float64 if k=='reward' else np.float32) for k in RAW_FIELDS}
    metrics=[];updates=np.empty((ROLLOUTS*PPO_EPOCHS,len(UPDATE_FIELDS)),np.float64);grads=np.empty((ROLLOUTS*PPO_EPOCHS,len(GROUPS)),np.float64)
    vraw={k:[] for k in V_FIELDS};vlogs=[];vcondition=[];states=[];best=-np.inf;best_update=None;validation_seconds=0.;start=time.perf_counter()
    def monitor(step):
        nonlocal best,best_update,validation_seconds
        ss=time.perf_counter();record,stats,bycase=validation(model,val);validation_seconds+=time.perf_counter()-ss
        for k in V_FIELDS:vraw[k].append(record[k])
        vlogs.append({'update':step,**stats});vcondition.extend([{'update':step,**r} for r in bycase]);fp=verify_scope(model,initial);delta=l2_changes(model,before)
        states.append({'update':step,'fingerprints':fp,'delta_l2':delta})
        if stats['nonzero_reward']>best:
            best,best_update=stats['nonzero_reward'],step;save_model(model,dest/'selected.pt',step,initial,delta)
    monitor(0)
    for ix,ep in enumerate(sched['order']):
        b=inputs.take(ep);cat=cats[ep].ravel();demand=req[ep].ravel();terminal=done[ep].ravel();require(bool(terminal[-1]),'Nonterminal rollout')
        record,act,score=rollout(model,b,cat,demand,sched['draw'][ix],sched['noise'][ix]);adv,ret=returns_for(model,act,score.reward,terminal)
        for k in RAW_FIELDS:raw[k][ix]=record[k]
        for epoch in range(PPO_EPOCHS):
            loss,actor,value,ent,kl,ratio=loss_for(model,b,act,adv,ret)
            require(torch.isfinite(loss),'Nonfinite training objective');require(float(ratio)<1e-4 if epoch==0 else torch.isfinite(ratio),'Initial action replay changed')
            optimizer.zero_grad(set_to_none=True);loss.backward();g=gradients(model);require(all(np.isfinite(g)),'Nonfinite module gradients')
            require(all(g[i]==0 for i,k in enumerate(GROUPS) if k not in ALLOW[model.mode]),'Frozen group has gradient')
            pre=nn.utils.clip_grad_norm_(params,.5,error_if_nonfinite=True);optimizer.step()
            j=ix*PPO_EPOCHS+epoch;updates[j]=(ix+1,epoch+1,float(loss.detach()),float(actor.detach()),float(value.detach()),float(ent.detach()),float(kl),float(pre),float(ratio));grads[j]=g
        fixed=env.process(cat,demand,record['action'],env.DEFAULT_FRACTIONS[record['action']]);metrics.append({'update':ix+1,'sampled_reward':float(score.reward.mean()),'route_accuracy':float(score.routed.mean()),'completion':float(score.complete.mean()),'budget_only_gain':float((score.reward-fixed.reward).mean()),'mean_loss':float(updates[ix*3:ix*3+3,2].mean())})
        if (ix+1)%VALIDATE_EVERY==0:monitor(ix+1);budget()
    finalfp=verify_scope(model,initial);finaldelta=l2_changes(model,before);save_model(model,dest/'final.pt',ROLLOUTS,initial,finaldelta)
    selected,meta=reload_model(dest/'selected.pt',(model.seed,model.path),model.obs,model.mode,model.signals,model.labels)
    selecteddelta=l2_changes(selected,before)
    for k in GROUPS:np.testing.assert_allclose(selecteddelta[k],meta['delta_l2'][k],rtol=0,atol=1e-12)
    # Actual optimizer steps are counted from Adam states; every permitted parameter with a gradient is accounted for.
    steps_by_group={}
    for group in optimizer.param_groups:
        counts=[int(optimizer.state[p]['step'].item()) if p in optimizer.state and 'step' in optimizer.state[p] else 0 for p in group['params']];steps_by_group[group['name']]=counts
    np.savez_compressed(dest/'rollout.npz',**raw);np.savez_compressed(dest/'updates.npz',values=updates,columns=np.array(UPDATE_FIELDS),gradient_norms=grads,groups=np.array(GROUPS))
    np.savez_compressed(dest/'validation_trace.npz',updates=np.array(CHECKPOINTS),**{k:np.stack(v) for k,v in vraw.items()})
    write_csv(dest/'training.csv',metrics);write_csv(dest/'validation.csv',vlogs);write_csv(dest/'validation_conditions.csv',vcondition);write_json(dest/'validation_fingerprints.json',states)
    group_records={k:{'allowed':k in ALLOW[model.mode],'initial':initial[k],'final':finalfp[k],'selected':meta['fingerprints'][k],
        'nonzero_gradient_steps':int(np.count_nonzero(grads[:,i])),'max_gradient_norm':float(grads[:,i].max()),'mean_gradient_norm':float(grads[:,i].mean()),
        'actual_final_delta_l2':finaldelta[k],'actual_selected_delta_l2':selecteddelta[k],
        'optimizer_parameter_steps':steps_by_group.get(k,[])} for i,k in enumerate(GROUPS)}
    result={'seed':model.seed,'path':model.path,'observation':model.obs,'mode':model.mode,'source':model.source,'rollouts':ROLLOUTS,'steps':ROLLOUTS*BATCH,
        'adam_steps':ROLLOUTS*PPO_EPOCHS,'trainable_parameters':trainable,'selected_update':best_update,'best_validation_reward':best,
        'final_validation_reward':vlogs[-1]['nonzero_reward'],'initial_validation_reward':vlogs[0]['nonzero_reward'],
        'selected_sha256':digest(dest/'selected.pt'),'final_sha256':digest(dest/'final.pt'),'groups':group_records,'seconds':time.perf_counter()-start,'validation_seconds':validation_seconds}
    write_json(dest/'receipt.json',result);print(f'{model.seed}/{model.obs}/{model.mode}: selected {best_update:3d}, val {best:.6f}, final {result["final_validation_reward"]:.6f}, {result["seconds"]:.1f}s',flush=True)
    return result


def smoke(pair,obs,mode,signals,labels,train,sched):
    m=initial_model(pair,obs,mode,signals,labels);initial=fingerprints(m);cats,req,done,_,inputs=train;ep=sched['order'][0];b=inputs.take(ep)
    _,act,result=rollout(m,b,cats[ep].ravel(),req[ep].ravel(),sched['draw'][0],sched['noise'][0]);adv,ret=returns_for(m,act,result.reward,done[ep].ravel());loss,*parts=loss_for(m,b,act,adv,ret)
    loss.backward();g=gradients(m);require(all(np.isfinite(g)) and any(g),'No finite live gradient in smoke')
    require(all(g[i]==0 for i,k in enumerate(GROUPS) if k not in ALLOW[mode]),'Frozen gradient in smoke');require(verify_scope(m,initial)==initial,'Smoke changed weights')
    return {'seed':pair[0],'observation':obs,'mode':mode,'loss':float(loss.detach()),'gradient_norms':dict(zip(GROUPS,g,strict=True)),'optimizer_steps':0}


def phase2(folder):
    dest=new_stage(folder,2);data=train_data(dest);sched_dir=dest/'schedules';sched_dir.mkdir();_,_,signals,labels,_,_=v1.inputs();initial={(r['seed'],r['observation']):r['initial'] for r in read_json(folder/'stage1'/'initial_fingerprints.json')}
    schedules={}
    for pair in PAIRS:
        sched=schedule(pair);schedules[pair[0]]=sched;np.savez_compressed(sched_dir/f'seed-{pair[0]}.npz',**sched)
    checks=[];pair=PAIRS[0];cat,req,done,mask=train_arrays(data,pair[1]);sched=schedules[pair[0]]
    for obs in OBS:
        inputs=make_inputs(cat,mask,obs);train=(cat,req,done,mask,inputs)
        for mode in MODES:checks.append(smoke(pair,obs,mode,signals,labels,train,sched))
    write_json(dest/'gradient_smoke.json',checks);print('Gradient smoke passed: six first-batch backward checks; no optimizer steps.',flush=True)
    rec=[]
    for pair in PAIRS:
        cat,req,done,mask=train_arrays(data,pair[1]);sched=schedules[pair[0]];val=val_arrays(data,pair[1])
        for obs in OBS:
            inputs=make_inputs(cat,mask,obs);train=(cat,req,done,mask,inputs)
            require(all(inputs.missing[ep].any() and (inputs.available[ep]&inputs.missing[ep]).any() for ep in sched['order']),'A rollout has no masked/history training signal')
            for mode in MODES:
                model=initial_model(pair,obs,mode,signals,labels);rec.append(fit(model,train,sched,val,fit_dir(dest,pair[0],obs,mode),initial[pair[0],obs]));budget()
    write_json(dest/'fit_receipts.json',rec);print('Stage2 complete: 30 equal-budget fits.',flush=True)


def new_test(dest):
    track=v1.new_track(TEST_SEED,TEST_EPISODES);masks,keys=v1.old.masks_for((TEST_EPISODES*TEST_REPEATS,LENGTH),[TEST_MASK_SEED]);arrays={'test_'+k:v for k,v in track.items()}|{'test_mask':masks}
    np.savez_compressed(dest/'test_trajectories_and_masks.npz',**arrays);write_json(dest/'test_provenance.json',{'seed':TEST_SEED,'episodes':TEST_EPISODES,'mask_entropy':keys,'repeats':TEST_REPEATS,'generated_after_stage2':True});return arrays


def method_views(folder,pair,obs,signals,labels):
    f=v1.load_frozen(pair,signals,labels);seed=pair[0]
    plain=objective.frozen_gru(OLD/'stage3'/'weights'/f'seed-{seed}'/'shared'/'gru.pt',v1.PLAIN)[0]
    task=objective.frozen_gru(OLD/'stage3'/'weights'/f'seed-{seed}'/obs/'task_gru.pt',v1.TASK_AWARE)[0]
    methods={'full':(f,None,'full'),'zero':(f,None,'zero'),'locf':(f,None,'locf'),'gru':(f,plain,'gru'),'markov':(f,None,'markov'),'A0':(f,task,'task_gru')}
    for mode in MODES:
        m,_=reload_model(fit_dir(folder/'stage2',seed,obs,mode)/'selected.pt',pair,obs,mode,signals,labels);methods[mode]=(view(m),m.gru,'task_gru')
    return methods


def phase3(folder):
    dest=new_stage(folder,3);data=new_test(dest);cats,req,sw,masks=v1.test_bank(data);offset=np.r_[0,np.cumsum(masks.sum(axis=(1,2)))];posts=[v1.posterior(cats,m) if m.any() else np.empty((0,len(TICKETS))) for m in masks]
    np.savez_compressed(dest/'analytic_posterior.npz',offsets=offset,posterior=np.concatenate(posts))
    _,_,signals,labels,_,_=v1.inputs();rawdir=dest/'raw';rawdir.mkdir();metrics=[];retention=[];retention_raw={};old=v1.arrays(v1.ARCH/'fresh_test.npz');oc,oreq,osw=old['category'],old['required'],old['switched']
    for pair in PAIRS:
        for obs in OBS:
            methods=method_views(folder,pair,obs,signals,labels);ref_values={};masked={}
            for j,name in enumerate(METHODS):
                f,gru,kind=methods[name];ref=v1.reference(f,cats,req)
                if j==0:
                    ref_values={k:np.empty((len(METHODS),*cats.shape),dtype=v.dtype) for k,v in ref.items()}
                    masked={k:np.empty((len(METHODS),int(offset[-1])),dtype=v.dtype) for k,v in ref.items()}
                for k in v1.FIELDS:ref_values[k][j]=ref[k]
                for i,(case,mask) in enumerate(zip(SCENARIOS,masks,strict=True)):
                    tr=v1.simulate(f,cats,req,mask,obs,kind,ref,gru,posts[i]);sl=slice(offset[i],offset[i+1])
                    for k in v1.FIELDS:masked[k][j,sl]=tr[k][mask]
                    identity={'seed':pair[0],'path':pair[1],'observation':obs,'scenario':case.key,'mode':case.mode,'rate':case.rate,'block':case.block,'missing_n':int(mask.sum()),'test_n':mask.size,'method':name}
                    metrics.extend(v1.measure(identity,cats,req,sw,mask,tr))
                if name in ('A0',*MODES):
                    oldref=v1.reference(f,oc,oreq);identity={'seed':pair[0],'path':pair[1],'observation':obs,'method':name}
                    retention.append(next(v1.measure(identity,oc,oreq,osw,np.zeros_like(oc,dtype=bool),oldref)))
                    prefix=f'{pair[0]}_{obs}_{name}';retention_raw[prefix+'_route']=f.route;retention_raw[prefix+'_fraction']=f.fraction
            np.savez_compressed(rawdir/f'seed-{pair[0]}-{obs}.npz',methods=np.array(METHODS),offsets=offset,**{'ref_'+k:v for k,v in ref_values.items()},**{'missing_'+k:v for k,v in masked.items()})
            print(f'Test {pair[0]}/{obs}: all nine methods and 16 scenarios.',flush=True);budget()
    write_csv(dest/'metrics.csv',metrics);write_csv(dest/'v7_retention.csv',retention);np.savez_compressed(dest/'v7_retention_actions.npz',**retention_raw);print('Stage3: common fresh test and V7 full-observation retention complete.',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('phase1','phase2','phase3'));p.add_argument('run',type=Path);a=p.parse_args();v6.v5.v4.setup_torch();globals()[a.stage](a.run)

if __name__=='__main__':main()
