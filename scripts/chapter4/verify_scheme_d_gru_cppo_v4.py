"""Independent replay of actions, masks, scoring and frozen ablations."""
from scripts.chapter4.scheme_d_gru_cppo_v4 import *
from scripts.chapter4.verify_scheme_d_gru_cppo_v2 import independently_replay_validation
eq=np.testing.assert_array_equal
def replay(pair):
    v.v6.v5.v4.setup_torch();seed=pair[0];dest=R/'test'
    c,q,sw,masks=v1.test_bank(v1.arrays(dest/'data.npz'))
    post=[oldverify.independent_posterior(c,z) if z.any() else None for z in masks]
    for i,z in enumerate(masks):
        if z.any():np.testing.assert_allclose(post[i],v1.posterior(c,z),atol=1e-12,rtol=0)
    records=rows(dest/f'{seed}.csv')
    idx={(r['obs'],r['method'],int(r['index']),r['subset']):r for r in records}
    assert len(idx)==len(records)
    vd=v1.arrays(R/'validation/data.npz');va=v1.arrays(R/'validation/actions.npz')
    for o in OBS:
        bank,plain=models(pair,o);data=v1.arrays(dest/f'{seed}_{o}.npz')
        for m,obj in bank.items():
            replayed=independently_replay_validation(obj,tuple(vd['validation_'+k] for k in ('category','required','mask')))
            for k,a in replayed.items():eq(a,va[f'{seed}_{o}_{m}_{k}'])
        for name in METHODS:
            model,kind,gru=resolve(name,bank,plain);f=v.view(model)
            full,zero,_=controls(name)
            for i,z in enumerate(masks):
                a=data[full+'_action'].copy();b=data[full+'_fraction'].copy()
                eq(a,f.route[c]);eq(b,f.fraction[c])
                if kind!='full' and z.any():
                    pred=oldverify.infer(f,c,z,o,'zero' if name.endswith('_empty') else kind,model=gru,post=post[i])
                    for k,w in [('action',a),('fraction',b)]:
                        val=data[f'{name}_{i}_{k}']
                        if not np.array_equal(pred[k],val):
                            print('audit',seed,o,name,i,k,np.count_nonzero(pred[k]!=val),np.max(abs(pred[k]-val)),flush=True)
                            assert k=='fraction' and name=='markov'
                            np.testing.assert_array_max_ulp(pred[k],val,maxulp=1)
                            eq(oldverify.infer(f,c,z,o,kind,post=v1.posterior(c,z))[k],val)
                            eq(oldverify.score(c[z],q[z],pred['action'],pred[k])[2],oldverify.score(c[z],q[z],pred['action'],val)[2])
                        if name.endswith('_empty'):eq(val,data[f'{zero}_{i}_{k}'])
                        w[z]=val
                mins,ok,done,reward=oldverify.score(c,q,a,b)
                fixed=oldverify.score(c,q,a,env.DEFAULT_FRACTIONS[a])[-1]
                first=np.zeros_like(z);first[:,0]=True
                for sub,sel in dict(all=np.ones_like(z),observed=~z,missing=z,switch=sw,missing_switch=z&sw,
                                    missing_stay=z&~sw&~first,missing_initial=z&first).items():
                    if not sel.any():continue
                    r=idx.pop((o,name,i,sub));assert int(r['n'])==sel.sum() and int(r['seed'])==seed and r['scenario']==SCENARIOS[i].key
                    assert float(r['rate'])==SCENARIOS[i].rate and int(r['block'])==SCENARIOS[i].block
                    for k,x in dict(reward=reward,accuracy=ok,completion=done,fixed=fixed,gain=reward-fixed,minutes=mins).items():
                        assert abs(float(r[k])-x[sel].mean())<1e-12
        print(seed,o,'replay OK',flush=True)
    assert not idx
    return len(records)
def verify():
    gate('environment');lock=gate('validation')
    assert read_json(R/'test/selection.json')['lock_sha']==digest(R/'validation/verification.json')
    a=v1.arrays(R/'validation/actions.npz')
    scores={m:np.mean([a[f'{s}_{o}_{m}_reward'][1:].mean() for s,_ in PAIRS for o in OBS]) for m in CAND}
    assert max(scores,key=scores.get)==lock['selected']
    for k in scores:assert abs(scores[k]-lock['scores'][k])<1e-12
    with ProcessPoolExecutor(5) as pool:n=sum(pool.map(replay,PAIRS))
    seal(R/'test',rows=n,decisions=len(METHODS)*10*16*955*16,ablation_equals_own_zero=True,selected=lock['selected'])
if __name__=='__main__':verify()
