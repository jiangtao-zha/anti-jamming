"""Generate holdout after checkpoint lock. Store only masked overrides of full predictions."""
from scripts.chapter4.scheme_d_gru_cppo_v3 import *
from scripts.chapter4.verify_scheme_d_gru_cppo_v3 import check,seal,eq
from concurrent.futures import ProcessPoolExecutor
DEST=R/'stage3'
METHODS=['A0']+[a+'_'+b for a in MODES for b in ('selected','final')]
def model_for(pair,obs,name,x,y):
    if name=='A0':return initial_model(pair,obs,'E',x,y)
    k,ck=name.split('_')
    return reload_model(fit_dir(R/'stage2',pair[0],obs,k)/(ck+'.pt'),pair,obs,k,x,y)[0]
def evaluate(pair):
    v6.v5.v4.setup_torch()
    c,q,sw,masks=v1.test_bank(v1.arrays(DEST/'test.npz'))
    _,_,x,y,_,_=v1.inputs();metrics=[]
    for obs in OBS:
        for name in METHODS:
            m=model_for(pair,obs,name,x,y);f=v.view(m);ref=v1.reference(f,c,q)
            data={'full_'+k:a for k,a in ref.items()}
            for i,(case,mask) in enumerate(zip(SCENARIOS,masks)):
                tr=v1.simulate(f,c,q,mask,obs,'task_gru',ref,m.gru)
                data.update({f'{i}_{k}':a[mask] for k,a in tr.items()})
                identity=dict(seed=pair[0],observation=obs,method=name,scenario=case.key,rate=case.rate,block=case.block,mode=case.mode)
                metrics.extend(v1.measure(identity,c,q,sw,mask,tr))
            np.savez_compressed(DEST/f'{pair[0]}_{obs}_{name}.npz',**data)
        print('Test',pair,obs,flush=True)
    write_csv(DEST/f'{pair[0]}.csv',metrics)
def phase3():
    gate(2);DEST.mkdir()
    data=v1.new_track(340001,191);mask,keys=v1.old.masks_for((955,16),[350001])
    np.savez_compressed(DEST/'test.npz',test_mask=mask,**{'test_'+k:a for k,a in data.items()})
    write_json(DEST/'provenance.json',dict(selection_sha=digest(R/'stage2/verification.json'),test=340001,masks=keys))
    with ProcessPoolExecutor(5) as pool:list(pool.map(evaluate,PAIRS))
def verify_pair(pair):
    v6.v5.v4.setup_torch()
    c,q,sw,masks=v1.test_bank(v1.arrays(DEST/'test.npz'))
    _,_,x,y,_,_=v1.inputs()
    records=rows(DEST/f'{pair[0]}.csv')
    lookup={(r['observation'],r['method'],r['scenario'],r['subset']):r for r in records}
    assert len(lookup)==len(records)
    for obs in OBS:
        for name in METHODS:
            m=model_for(pair,obs,name,x,y);f=v.view(m)
            data=v1.arrays(DEST/f'{pair[0]}_{obs}_{name}.npz')
            ref={k:data['full_'+k] for k in v1.FIELDS}
            eq(ref['action'],f.route[c]);eq(ref['fraction'],f.fraction[c]);eq(ref['state_pred'],c)
            for i,(case,mask) in enumerate(zip(SCENARIOS,masks)):
                tr={k:a.copy() for k,a in ref.items()}
                if mask.any():
                    preds=check.oldverify.infer(f,c,mask,obs,'task_gru',model=m.gru)
                    for k,a in preds.items():eq(data[f'{i}_{k}'],a)
                for k in v1.FIELDS:tr[k][mask]=data[f'{i}_{k}']
                for subset,sel in v1.scopes(mask,sw).items():
                    if sel.any():
                        row=lookup.pop((obs,name,case.key,subset))
                        assert int(row['seed'])==pair[0] and float(row['rate'])==case.rate and int(row['block'])==case.block
                        check.oldverify.validate_measurement(row,c,q,mask,sw,tr)
        print('Replay',pair,obs,flush=True)
    assert not lookup
    return len(records)
def verify3():
    gate(2);_,seen=check.verify_data(OLD)
    check.verify_split(v1.arrays(OLD/'stage3/test_trajectories_and_masks.npz'),'test',240001,191,False,[250001],seen)
    check.verify_split(v1.arrays(DEST/'test.npz'),'test',340001,191,False,[350001],seen)
    with ProcessPoolExecutor(5) as pool:n=sum(pool.map(verify_pair,PAIRS))
    seal(3,rows=n,decisions=11*10*16*955*16)
if __name__=='__main__':
    v6.v5.v4.setup_torch()
    {'test':phase3,'verify':verify3}[sys.argv[1]]()
