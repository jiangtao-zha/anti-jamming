"""Frozen-model confirmation on Scheme D synthetic office tickets only."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from scripts.chapter4 import evaluate_scheme_d_gru_cppo_v3 as prev
from scripts.chapter4 import scheme_d_gru_cppo_v2 as v
from scripts.chapter4.verify_scheme_d_gru_cppo_v2 import verify_data,verify_split,oldverify
from scripts.chapter4.scheme_d_gru_cppo_v2 import (v1,env,PAIRS,OBS,SCENARIOS,digest,read_json,write_json,write_csv,rows,require)
R=Path('results/workflow/chapter4-scheme-d-gru-cppo-v4')
BASE='daa3a2d035d9cbad8e55fde75da098539a377865'
CAND=('V1','A','C','D')
PRIMARY=('full','zero','locf','gru','V1','A','C','D','markov')
METHODS=PRIMARY+tuple(m+'_'+b for m in CAND for b in (['empty'] if m=='V1' else ['full','zero','locf','empty']))
def controls(name):
    k=name.split('_')[0]
    p=k+'_' if k in ('A','C','D') else ''
    return [p+b for b in ('full','zero','locf')]
def seal(folder,**stats):
    write_json(folder/'verification.json',dict(base=BASE,verdict='PASS',subjects=v.subjects(folder),stats=stats))
    print(folder.name,stats,flush=True)
def gate(name):
    a=read_json(R/name/'verification.json')
    assert a['base']==BASE and a['verdict']=='PASS'
    for p,h in a['subjects'].items():require(digest(Path(p))==h,p)
    return a['stats']
class Empty(torch.nn.Module):
    def __init__(self,module):
        super().__init__();self.module=module
    def forward(self,x,available):
        blank=torch.zeros_like(x);blank[:,:,-1]=1
        return self.module(blank,torch.zeros_like(available))
def models(pair,obs):
    _,_,x,y,_,_=v1.inputs()
    bank={}
    for m in CAND:
        model=prev.model_for(pair,obs,'A0' if m=='V1' else m+'_selected',x,y)
        for g in model.groups().values():g.eval().requires_grad_(False)
        bank[m]=model
    file=v.OLD/'stage3/weights'/f'seed-{pair[0]}'/'shared/gru.pt'
    rec=next(t for t in rows(v.OLD/'stage3/selected_validation.csv') if int(t['seed'])==pair[0] and t['observation']=='shared')
    assert digest(file)==rec['checkpoint_sha256']
    plain=v.objective.frozen_gru(file,v1.PLAIN)[0]
    return bank,plain
def fingerprints(bank,plain):
    out={'plain':v.sha_tensors(plain.state_dict().items())}
    for name,m in bank.items():
        assert all(not g.training and not any(p.requires_grad for p in g.parameters()) for g in m.groups().values())
        out[name]=v.fingerprints(m)
    return out
def prepare():
    dest=R/'environment';dest.mkdir()
    _,kernel,h,_,_=v1.check_env();prior=read_json(prev.R/'stage1/environment.json')
    assert len(h)==18
    for path in (v.OLD/'stage1/environment_check.json',prev.OLD/'stage1/environment_check.json',prev.R/'stage1/environment.json'):
        old=read_json(path);assert old['core_source_sha256']==h
        for k in ('states','initial','matrix'):np.testing.assert_array_equal(getattr(kernel,k),old['kernel'][k])
    files=read_json(prev.R/'delivery_manifest.json')['files']
    for path,rec in files.items():
        if Path(path).parent!=Path('.'):require(digest(Path(path))==rec['sha256'],path)
    write_json(dest/'environment.json',dict(base=BASE,core=h,kernel=prior['kernel'],resources=env.specification(),window=v1.WINDOW,
        scenarios=[vars(c) for c in SCENARIOS],pairs=PAIRS,plan=digest(Path('PLAN.md')),task=digest(Path('TASK.md')),training_steps=0))
    fp={}
    for pair in PAIRS:
        for o in OBS:
            bank,plain=models(pair,o);fp[f'{pair[0]}_{o}']=fingerprints(bank,plain)
    write_json(dest/'models.json',fp)
    seal(dest,core=18,groups=len(fp),updates=0)
def split(dest,seed,n,repeats,maskseed):
    _,seen=verify_data(prev.OLD)
    for file,s,m in [(prev.OLD/'stage3/test_trajectories_and_masks.npz',240001,250001),(prev.DEST/'test.npz',340001,350001)]:
        verify_split(v1.arrays(file),'test',s,191,False,[m],seen)
    if repeats>1:verify_split(v1.arrays(R/'validation/data.npz'),'validation',430001,80,False,[430002],seen)
    name='test' if repeats>1 else 'validation'
    track=v1.new_track(seed,n);mask,keys=v1.old.masks_for((n*repeats,16),[maskseed])
    data={name+'_'+k:a for k,a in track.items()};data[name+'_mask']=mask
    verify_split(data,name,seed,n,False,[maskseed],seen)
    np.savez_compressed(dest/'data.npz',**data)
    write_json(dest/'split.json',dict(seed=seed,episodes=n,repeats=repeats,entropy=keys,unique_with_prior=len(seen)))
    return data
def select():
    gate('environment');dest=R/'validation';dest.mkdir()
    d=split(dest,430001,80,1,430002);b=tuple(d['validation_'+k] for k in ('category','required','mask'))
    records=[];raw={}
    for pair in PAIRS:
        for o in OBS:
            bank,plain=models(pair,o)
            for m,obj in bank.items():
                a,stats,log=v.validation(obj,b)
                for k,t in a.items():raw[f'{pair[0]}_{o}_{m}_{k}']=t
                for i,entry in enumerate(log):
                    q=oldverify.score(b[0],b[1],a['action'][i],a['fraction'][i])[-1]
                    np.testing.assert_array_equal(q,a['reward'][i]);assert q.mean()==entry['reward']
                    records.append(dict(seed=pair[0],obs=o,method=m,index=i,**entry))
    np.savez_compressed(dest/'actions.npz',**raw);write_csv(dest/'metrics.csv',records)
    scores={m:float(np.mean([r['reward'] for r in records if r['method']==m and r['index']])) for m in CAND}
    seal(dest,scores=scores,selected=max(scores,key=scores.get),plan=digest(Path('PLAN.md')))

def resolve(name,bank,plain):
    model=bank.get(name.split('_')[0],bank['V1'])
    k=name.split('_')[-1]
    if name in CAND:return model,'task_gru',model.gru
    if k=='empty':return model,'task_gru',Empty(model.gru).eval()
    return model,k,plain if k=='gru' else None
def run_pair(pair):
    v.v6.v5.v4.setup_torch();dest=R/'test';seed=pair[0]
    c,q,sw,masks=v1.test_bank(v1.arrays(dest/'data.npz'))
    posts=[v1.posterior(c,z) if z.any() else None for z in masks]
    records=[]
    for o in OBS:
        bank,plain=models(pair,o);fp=read_json(R/'environment/models.json')[f'{seed}_{o}']
        assert fp==fingerprints(bank,plain)
        raw={};cache={}
        for name in METHODS:
            model,kind,gru=resolve(name,bank,plain)
            f=v.view(model);ref=v1.reference(f,c,q)
            if name in ('full','A_full','C_full','D_full'):
                for k in ('action','fraction'):raw[name+'_'+k]=ref[k]
            for i,(case,z) in enumerate(zip(SCENARIOS,masks)):
                tr=v1.simulate(f,c,q,z,o,kind,ref,gru,posts[i])
                for k in ('action','fraction'):
                    if kind!='full':raw[f'{name}_{i}_{k}']=tr[k][z]
                score=env.process(c,q,tr['action'],tr['fraction'])
                fixed=env.process(c,q,tr['action'],env.DEFAULT_FRACTIONS[tr['action']])
                np.testing.assert_array_equal(tr['reward'],score.reward)
                for sub,idx in v1.scopes(z,sw).items():
                    if not idx.any():continue
                    records.append(dict(seed=seed,obs=o,method=name,index=i,scenario=case.key,rate=case.rate,mode=case.mode,block=case.block,subset=sub,n=int(idx.sum()),
                        reward=score.reward[idx].mean(),accuracy=score.routed[idx].mean(),completion=score.complete[idx].mean(),fixed=fixed.reward[idx].mean(),
                        gain=(score.reward[idx]-fixed.reward[idx]).mean(),minutes=score.budget[idx].mean()))
        assert fp==fingerprints(bank,plain)
        np.savez_compressed(dest/f'{seed}_{o}.npz',**raw)
        print(seed,o,'frozen',len(METHODS),flush=True)
    write_csv(dest/f'{seed}.csv',records)
def test():
    gate('environment');lock=gate('validation');assert lock['plan']==digest(Path('PLAN.md'))
    dest=R/'test';dest.mkdir()
    write_json(dest/'selection.json',dict(**lock,lock_sha=digest(R/'validation/verification.json')))
    split(dest,440001,191,5,450001)
    with ProcessPoolExecutor(5) as pool:list(pool.map(run_pair,PAIRS))
if __name__=='__main__':
    v.v6.v5.v4.setup_torch()
    {'environment':prepare,'select':select,'test':test}[sys.argv[1]]()
