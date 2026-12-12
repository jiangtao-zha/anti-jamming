"""Paired initialization study on the original synthetic office benchmark only."""
from scripts.chapter4 import scheme_d_gru_cppo_v2 as v
from scripts.chapter4.scheme_d_gru_cppo_v2 import (
    np,torch,nn,Path,time,v1,v6,env,read_json,write_json,digest,require,write_csv,rows,
    BATCH,RAW_FIELDS,V_FIELDS,PPO_EPOCHS,UPDATE_FIELDS,GROUPS,LR,PAIRS,OBS,SCENARIOS,
    fit_dir,snapshot,fingerprints,l2_changes,validation,rollout,returns_for,gradients,make_inputs)
from scripts.chapter4.missing import TicketGRU
import sys
R=Path('results/workflow/chapter4-scheme-d-gru-cppo-v3')
OLD=R.with_name(v.RUN_ID)
BASE='3ff6065363d995f279b7f42c5587ac6561b203ea'
MODES='ABCDE'
ROLLOUTS=1200
CHECKPOINTS=tuple(range(0,101,10))+tuple(range(150,1201,50))
def budget():
    cfg=read_json(Path('FEEDBACK.json'))
    require(time.time()-cfg['started_at']<cfg['wall_budget_seconds'],'wall budget')
def gate(i):
    g=read_json(R/f'stage{i}/verification.json')
    require(g['verdict']=='PASS' and g['base']==BASE,'gate')
    for p,h in g['subjects'].items():require(digest(Path(p))==h,p)
def initial_model(pair,obs,mode,signals,labels):
    seed,path=pair
    if mode=='E':
        m=v.initial_model(pair,obs,'C',signals,labels);m.mode=mode;return m
    if mode=='D':
        f=v1.load_frozen(pair,signals,labels);a=f.agent;src={'cppo':f.file_hash}
    else:
        a=v6.make_agent('cppo',signals,labels,seed);src={'cppo_seed':seed}
    a.feature_extractor.eval()
    with torch.no_grad():dim=a.feature_extractor(torch.from_numpy(signals)).shape[-1]
    torch.manual_seed(seed+310000)
    gru=TicketGRU(dim,v1.TASK_AWARE,32)
    m=v.Joint(seed,path,obs,mode,a,gru,signals,labels,src|{'gru_seed':seed+310000})
    for module in m.groups().values():module.eval().requires_grad_(True)
    return m
def verify_scope(m,initial):
    fp=fingerprints(m)
    for k,g in m.groups().items():
        assert fp[k]['buffers']==initial[k]['buffers'] and not g.training
    return fp
def save_model(m,file,step,initial,delta):
    torch.save({'groups':{k:g.state_dict() for k,g in m.groups().items()},'meta':dict(seed=m.seed,obs=m.obs,mode=m.mode,update=step,initial=initial,delta_l2=delta,fingerprints=fingerprints(m))},file)
def reload_model(file,pair,obs,mode,signals,labels):
    m=initial_model(pair,obs,mode,signals,labels);d=torch.load(file,weights_only=True);meta=d['meta']
    assert meta['initial']==fingerprints(m) and (meta['seed'],meta['obs'],meta['mode'])==(pair[0],obs,mode)
    for k,g in m.groups().items():g.load_state_dict(d['groups'][k])
    assert verify_scope(m,meta['initial'])==meta['fingerprints']
    return m,meta
def schedule(pair):
    old=v.schedule(pair);blocks=[old]
    for i in [1,2]:
        rng=np.random.default_rng([*pair,v.SCHEDULE_SEED,i])
        blocks.append(dict(order=np.concatenate([rng.permutation(1600) for _ in range(4)]).reshape(400,16).astype(np.int32),
            draw=rng.random((400,256),dtype=np.float32),noise=rng.standard_normal((400,256),dtype=np.float32)))
    return {k:np.concatenate([b[k] for b in blocks]) for k in old}
def phase1():
    dest=R/'stage1';dest.mkdir()
    manifest=read_json(OLD/'delivery_manifest.json')['files']
    for name,entry in manifest.items():
        p=Path(name)
        if p.parent!=Path('.'):require(digest(p)==entry['sha256'],name)
    _,kernel,hashes,x,y=v1.check_env();prior=read_json(OLD/'stage1/environment_check.json')
    assert len(hashes)==18 and hashes==prior['core_source_sha256']
    for k in ('states','matrix','initial'):np.testing.assert_array_equal(getattr(kernel,k),prior['kernel'][k])
    write_json(dest/'environment.json',prior)
    write_json(dest/'config.json',dict(base=BASE,plan=digest(Path('PLAN.md')),task=digest(Path('TASK.md')),rates=LR,updates=CHECKPOINTS,threshold=.55,
        steps=307200,ppo_epochs=3,aux_mse=1,stages=[400]*3,normalization='eval, affine follows CNN',modes=MODES,pairs=PAIRS,
        test_seed=340001,mask_seed=350001,original_ppo={k:v.configuration()[k] for k in ('gamma','gae_lambda','clip','entropy_coef','grad_clip','value_clip_eps','gru_window','gru_hidden','batch','scenarios')}))
    records=[]
    for pair in PAIRS:
        for obs in OBS:
            for mode in MODES:
                m=initial_model(pair,obs,mode,x,y)
                records.append(dict(seed=pair[0],obs=obs,mode=mode,source=m.source,fp=fingerprints(m)))
    write_json(dest/'initial.json',records)
def fit(model,train,sched,val,dest,initial):
    dest.mkdir(parents=True);before=snapshot(model);require(fingerprints(model)==initial,'Initial group tensors not paired')
    require((model.agent.gamma,model.agent.gae_lambda,model.agent.eps_clip,model.agent.entropy_coef,model.agent.value_clip_eps,model.agent.max_grad_norm)==(.99,.95,.2,.01,.2,.5),'Historical PPO coefficients changed')
    optimizer=torch.optim.Adam([{'params':list(g.parameters()),'name':k,'lr':LR[k]} for k,g in model.groups().items()]);params=[p for g in optimizer.param_groups for p in g['params']];trainable=sum(p.numel() for p in params)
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
    full=make_inputs(cats,np.zeros_like(mask),model.obs) if model.mode=='B' else None
    passed=None;aux_log=[];phase_log=[];phase_start=time.perf_counter()
    aux_seconds=0.;supervised=0;stages=[]
    for ix,ep in enumerate(sched['order']):
        if ix%400==0:
            if model.mode=='B' and ix==400:
                passed=bool(vlogs[-1]['full_route_accuracy']>=.80 and vlogs[-1]['full_reward']>0)
            stage='joint'
            if model.mode=='B' and ix<800:
                stage='base' if ix<400 or not passed else 'compensate'
            allowed={'base':GROUPS[1:],'compensate':('gru',),'joint':GROUPS}[stage]
            for k,g in model.groups().items():g.requires_grad_(k in allowed)
            stage_before=snapshot(model)
        b=(full if stage=='base' else inputs).take(ep);cat=cats[ep].ravel();demand=req[ep].ravel();terminal=done[ep].ravel();require(bool(terminal[-1]),'Nonterminal rollout')
        record,act,score=rollout(model,b,cat,demand,sched['draw'][ix],sched['noise'][ix]);adv,ret=returns_for(model,act,score.reward,terminal)
        for k in RAW_FIELDS:raw[k][ix]=record[k]
        for epoch in range(PPO_EPOCHS):
            loss,actor,value,ent,kl,ratio=v.loss_for(model,b,act,adv,ret)
            if model.mode=='C':
                ts=time.perf_counter()
                table=model.feature_table()
                hist=b.history[b.missing];dim=len(v.TICKETS)
                encoded=torch.cat((hist[...,:dim]@table,hist[...,dim:]),-1)
                pred=model.gru(encoded,b.available[b.missing])
                target=table.detach()[torch.from_numpy(cat.astype(np.int64))[b.missing]]
                aux=nn.functional.mse_loss(pred,target)
                loss=loss+aux
                aux_log.append((ix+1,epoch+1,len(target),float(aux.detach())))
                if epoch==0:supervised+=len(target)
                aux_seconds+=time.perf_counter()-ts
            require(torch.isfinite(loss),'Nonfinite training objective');require(float(ratio)<1e-4 if epoch==0 else torch.isfinite(ratio),'Initial action replay changed')
            optimizer.zero_grad(set_to_none=True);loss.backward();g=gradients(model);require(all(np.isfinite(g)),'Nonfinite module gradients')
            require(all(g[i]==0 for i,k in enumerate(GROUPS) if k not in allowed),'Frozen group has gradient')
            pre=nn.utils.clip_grad_norm_(params,.5,error_if_nonfinite=True);optimizer.step()
            j=ix*PPO_EPOCHS+epoch;updates[j]=(ix+1,epoch+1,float(loss.detach()),float(actor.detach()),float(value.detach()),float(ent.detach()),float(kl),float(pre),float(ratio));grads[j]=g
        fixed=env.process(cat,demand,record['action'],env.DEFAULT_FRACTIONS[record['action']]);metrics.append({'update':ix+1,'sampled_reward':float(score.reward.mean()),'route_accuracy':float(score.routed.mean()),'completion':float(score.complete.mean()),'budget_only_gain':float((score.reward-fixed.reward).mean()),'mean_loss':float(updates[ix*3:ix*3+3,2].mean())})
        if ix+1 in CHECKPOINTS:monitor(ix+1);budget()
        if (ix+1)%400==0:
            changes=l2_changes(model,stage_before)
            for k in GROUPS:require((changes[k]>0)==(k in allowed),'stage update mismatch '+k)
            stages.append(dict(end=ix+1,stage=stage,seconds=time.perf_counter()-phase_start,delta=changes,allowed=allowed))
            phase_start=time.perf_counter()
    if aux_log:np.save(dest/'auxiliary.npy',np.array(aux_log))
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
    group_records={k:{'allowed':True,'initial':initial[k],'final':finalfp[k],'selected':meta['fingerprints'][k],
        'nonzero_gradient_steps':int(np.count_nonzero(grads[:,i])),'max_gradient_norm':float(grads[:,i].max()),'mean_gradient_norm':float(grads[:,i].mean()),
        'actual_final_delta_l2':finaldelta[k],'actual_selected_delta_l2':selecteddelta[k],
        'optimizer_parameter_steps':steps_by_group.get(k,[])} for i,k in enumerate(GROUPS)}
    result={'seed':model.seed,'path':model.path,'observation':model.obs,'mode':model.mode,'source':model.source,'stages':stages,'base_pass':passed,'supervised_samples':supervised,'aux_forward_seconds':aux_seconds,'rollouts':ROLLOUTS,'steps':ROLLOUTS*BATCH,
        'adam_steps':ROLLOUTS*PPO_EPOCHS,'trainable_parameters':trainable,'selected_update':best_update,'best_validation_reward':best,
        'final_validation_reward':vlogs[-1]['nonzero_reward'],'initial_validation_reward':vlogs[0]['nonzero_reward'],
        'selected_sha256':digest(dest/'selected.pt'),'final_sha256':digest(dest/'final.pt'),'groups':group_records,'seconds':time.perf_counter()-start,'validation_seconds':validation_seconds}
    write_json(dest/'receipt.json',result);print(f'{model.seed}/{model.obs}/{model.mode}: selected {best_update:3d}, val {best:.6f}, final {result["final_validation_reward"]:.6f}, {result["seconds"]:.1f}s',flush=True)
    return result


def worker(pair):
    v.v6.v5.v4.setup_torch()
    dest=R/'stage2';data=v1.arrays(OLD/'stage2/trajectories_and_masks.npz')
    _,_,x,y,_,_=v1.inputs()
    init={(r['seed'],r['obs'],r['mode']):r['fp'] for r in read_json(R/'stage1/initial.json')}
    sched=schedule(pair);np.savez_compressed(dest/f'{pair[0]}.npz',**sched)
    cat,req,done,mask=v.train_arrays(data,pair[1]);val=v.val_arrays(data,pair[1])
    for obs in OBS:
        train=cat,req,done,mask,make_inputs(cat,mask,obs)
        for mode in MODES:
            d=fit_dir(dest,pair[0],obs,mode)
            if (d/'receipt.json').exists():continue
            m=initial_model(pair,obs,mode,x,y)
            fit(m,train,sched,val,d,init[pair[0],obs,mode])
def phase2():
    from concurrent.futures import ProcessPoolExecutor
    gate(1);(R/'stage2').mkdir(exist_ok=True)
    with ProcessPoolExecutor(5) as pool:list(pool.map(worker,PAIRS))
