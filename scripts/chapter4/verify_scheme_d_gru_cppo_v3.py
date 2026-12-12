"""Read-only checks; only verification receipts are added."""
from scripts.chapter4.scheme_d_gru_cppo_v3 import *
def seal(i,**stats):
    dest=R/f'stage{i}'
    sub=v.subjects(dest)
    if i==1:sub.update({str(p):digest(p) for p in (Path('PLAN.md'),Path('TASK.md'))})
    if i==2:sub[str(Path(v.__file__).with_name('scheme_d_gru_cppo_v3.py'))]=digest(Path(v.__file__).with_name('scheme_d_gru_cppo_v3.py'))
    write_json(dest/'verification.json',dict(base=BASE,stage=i,subjects=sub,verdict='PASS',native_agent_review=False,stats=stats))
    print(i,'PASS',stats,flush=True)
def verify1():
    init={(r['seed'],r['obs'],r['mode']):r['fp'] for r in read_json(R/'stage1/initial.json')}
    _,_,x,y,_,_=v1.inputs()
    for seed,path in PAIRS:
        for obs in OBS:
            a,b,c,d,e=[init[seed,obs,k] for k in MODES]
            assert a==b==c and d['gru']==a['gru']!=e['gru']
            assert all(d[k]==e[k] for k in GROUPS[1:]) and a['feature']!=e['feature']
            assert a['feature']['buffers']==init[42,'partial','A']['feature']['buffers']
            assert e=={k:g['initial'] for k,g in read_json(fit_dir(OLD/'stage2',seed,obs,'C')/'receipt.json')['groups'].items()}
    replay={}
    for label,file,metrics,method in [('V1',v.OLD/'stage2/trajectories_and_masks.npz',v.OLD/'stage3/metrics.csv','task_gru'),('V2selected',OLD/'stage3/test_trajectories_and_masks.npz',OLD/'stage3/metrics.csv','C'),('V2terminal',OLD/'stage3/test_trajectories_and_masks.npz',OLD/'stage3/terminal_diagnostic/metrics.csv','C')]:
        cats,req,sw,masks=v1.test_bank(v1.arrays(file))
        lookup={(int(r['seed']),r['observation'],r['scenario']):r for r in rows(metrics) if r['method']==method and r['subset']=='all'}
        scores=[]
        for pair in PAIRS:
            for obs in OBS:
                if label=='V1':m=initial_model(pair,obs,'E',x,y)
                else:
                    ck='final.pt' if label=='V2terminal' else 'selected.pt'
                    m,_=v.reload_model(fit_dir(OLD/'stage2',pair[0],obs,'C')/ck,pair,obs,'C',x,y)
                f=v.view(m);ref=v1.reference(f,cats,req)
                for j,mask in enumerate(masks):
                    tr=v1.simulate(f,cats,req,mask,obs,'task_gru',ref,m.gru)
                    r=lookup.pop((pair[0],obs,SCENARIOS[j].key))
                    q=env.process(cats,req,tr['action'],tr['fraction'])
                    np.testing.assert_allclose([q.reward.mean(),q.routed.mean(),q.complete.mean()],[float(r[k]) for k in ('reward','route_accuracy','completion')],rtol=0,atol=1e-12)
                    if j:scores.append(q.reward.mean())
        assert not lookup
        replay[label]=float(np.mean(scores));print(label,replay[label],flush=True)
    seal(1,replay=replay,files=18,initializations=len(init))

from scripts.chapter4 import verify_scheme_d_gru_cppo_v2 as check
eq=np.testing.assert_array_equal
def verify2():
    gate(1)
    data,_=check.verify_data(OLD)
    _,_,x,y,_,_=v1.inputs()
    dest=R/'stage2';summary=[]
    for pair in PAIRS:
        plan=v1.arrays(dest/f'{pair[0]}.npz')
        for k,a in schedule(pair).items():eq(plan[k],a)
        for a in plan['order'].reshape(12,1600):eq(np.sort(a),np.arange(1600))
        cat,req,_,mask=[a[plan['order']].reshape(1200,256) for a in v.train_arrays(data,pair[1])]
        vc,vr,vm=bank=v.val_arrays(data,pair[1])
        for obs in OBS:
            for mode in MODES:
                d=fit_dir(dest,pair[0],obs,mode);r=read_json(d/'receipt.json')
                assert (r['steps'],r['adam_steps'])==(307200,3600)
                raw=v1.arrays(d/'rollout.npz');logs=rows(d/'training.csv')
                eq(raw['mean']+raw['std']*plan['noise'],raw['latent'])
                eq(v.squash_unit(torch.from_numpy(raw['latent'])).numpy(),raw['fraction'])
                assert (plan['draw']>=raw['cdf_low']-1e-7).all() and (plan['draw']<=raw['cdf_high']+1e-6).all()
                def score(c,q,a,f,rew):
                    _,ok,done,value=check.oldverify.score(c,q,a,f);eq(value,rew)
                    fixed=check.oldverify.score(c,q,a,env.DEFAULT_FRACTIONS[a])[-1]
                    return value,ok,done,value-fixed
                fields=['reward','route_accuracy','completion','budget_only_gain']
                for k,val in zip(fields,score(cat,req,raw['action'],raw['fraction'],raw['reward'])):
                    check.close([float(t['sampled_reward' if k=='reward' else k]) for t in logs],val.mean(1))
                u=v1.arrays(d/'updates.npz');g=u['gradient_norms'];loss=u['values']
                assert g.shape==(3600,7) and np.isfinite(g).all() and np.isfinite(loss).all()
                eq(loss[:,0],np.repeat(np.arange(1,1201),3))
                check.close(loss[:,7],np.linalg.norm(g,axis=1),atol=2e-6,rtol=128*np.finfo(np.float32).eps)
                aux=0
                if mode=='C':
                    z=np.load(d/'auxiliary.npy');eq(z[:,2],np.repeat(mask.sum(1),3));aux=z[:,3]
                    assert r['supervised_samples']==mask.sum()
                check.close(loss[:,2],loss[:,3]+.5*loss[:,4]+aux,atol=1e-6,rtol=1e-6)
                if mode=='E':
                    prior=v1.arrays(fit_dir(OLD/'stage2',pair[0],obs,'C')/'rollout.npz')
                    for name in prior:eq(raw[name][:400],prior[name])
                states=read_json(d/'validation_fingerprints.json');eq([a['update'] for a in states],CHECKPOINTS)
                for t in states:
                    for k in GROUPS:assert t['fingerprints'][k]['buffers']==states[0]['fingerprints'][k]['buffers']
                vals=rows(d/'validation.csv');trace=v1.arrays(d/'validation_trace.npz')
                eq(trace['updates'],CHECKPOINTS)
                for k in V_FIELDS:assert trace[k].shape==(len(CHECKPOINTS),16,80,16)
                for k,val in zip(fields,score(np.broadcast_to(vc,trace['action'].shape),np.broadcast_to(vr,trace['action'].shape),trace['action'],trace['fraction'],trace['reward'])):
                    check.close([float(t['full_'+k]) for t in vals],val[:,0].mean((1,2)))
                    check.close([float(t['nonzero_'+k]) for t in vals],val[:,1:].mean((1,2,3)))
                if mode=='B':
                    base=vals[CHECKPOINTS.index(400)]
                    assert r['base_pass']==(float(base['full_reward'])>0 and float(base['full_route_accuracy'])>=.8)
                for j,st in enumerate(r['stages']):
                    allowed=GROUPS
                    if mode=='B' and j<2:allowed=GROUPS[1:] if not j or not r['base_pass'] else ('gru',)
                    assert tuple(st['allowed'])==allowed
                    for i,k in enumerate(GROUPS):
                        assert (k in allowed)==bool(g[j*1200:(j+1)*1200,i].any())==(st['delta'][k]>0)
                best=int(np.argmax([float(t['nonzero_reward']) for t in vals]))
                assert CHECKPOINTS[best]==r['selected_update']
                for ck,idx in [('selected',best),('final',-1)]:
                    m,meta=reload_model(d/(ck+'.pt'),pair,obs,mode,x,y)
                    assert meta['fingerprints']==states[idx]['fingerprints'] and meta['update']==CHECKPOINTS[idx]
                    for k,value in check.independently_replay_validation(m,bank).items():eq(value,trace[k][idx])
                summary.append([pair[0],obs,mode,r['selected_update']])
            print('Verified',pair,obs,flush=True)
    seal(2,fits=len(summary),updates=180000,interactions=15360000,exact_v2_prefix=10)
