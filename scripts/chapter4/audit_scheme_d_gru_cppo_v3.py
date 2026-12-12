"""Rebuild summary values from raw verified rows, without rerunning optimization."""
from scripts.chapter4.analyze_scheme_d_gru_cppo_v3 import *
from PIL import Image
import statistics as st

def audit():
    gate(3)
    raw=defaultdict(list)
    for seed in SEEDS:
        for r in rows(DEST/f'{seed}.csv'):
            if r['subset'] not in ['all','missing','missing_switch','observed']:continue
            rate=round(float(r['rate'])*100)
            if not rate and r['subset']!='all':continue
            keys=['rate0'] if not rate else [r['subset']]
            if rate and r['subset']=='all':
                keys+=['rate'+str(rate),'random' if r['mode']=='random' else 'burst'+r['block']]
            for key in keys:
                for ob in (r['observation'],'combined'):raw[seed,ob,key,r['method']].append(r)
    scores=defaultdict(list)
    for r in rows(OUT/'seed.csv'):
        key=r['observation'],r['scope'],r['method']
        group=raw.pop((int(r['seed']),*key))
        for k in FIELDS:
            z=st.mean(float(t[k]) for t in group if t[k])
            assert abs(z-float(r[k]))<1e-12
            scores[key+(k,)].append(z)
        assert abs(float(r['reward'])-float(r['fixed_reward'])-float(r['budget_only_gain']))<1e-12
    assert not raw
    def verify_stats(r,z,p=''):
        assert len(z)==5
        check.close([float(r[p+t]) for t in ['mean','sd','worst']],[st.mean(z),st.stdev(z),min(z)])
    for r in rows(OUT/'summary.csv'):
        for k in FIELDS:verify_stats(r,scores[r['observation'],r['scope'],r['method'],k],k+'_')
    for r in rows(OUT/'paired.csv'):
        a,b=[scores[r['observation'],r['scope'],r[m],r['metric']] for m in ['left','right']]
        z=[x-y for x,y in zip(a,b)];verify_stats(r,z)
        check.close(z,[float(r[f'delta_{s}']) for s in SEEDS])
        assert sum(float(r[f'delta_{s}'])>0 for s in SEEDS)==int(r['positive'])
    val=defaultdict(list);tr=defaultdict(list)
    for r in rows(OUT/'cost_and_stability.csv'):
        key=r['observation'],r['method'];d=fit_dir(R/'stage2',int(r['seed']),*key);vlog=rows(d/'validation.csv')
        y=[float(t['nonzero_reward']) for t in vlog]
        assert r['threshold_steps']==next((str(t*256) for t,x in zip(CHECKPOINTS,y) if x>=.55),'NA')
        for start,k in [(400,'mid_drop'),(800,'late_drop')]:
            z=[x for x,t in zip(y,CHECKPOINTS) if start<=t<=start+400]
            check.close(float(r[k]),max(max(z[:i+1])-x for i,x in enumerate(z)))
        for t in vlog:
            for k in ('reward','route_accuracy','budget_only_gain','completion'):
                val[key+(k,int(t['update'])*256)].append(float(t['nonzero_'+k]))
        logs=rows(d/'training.csv')
        for i in range(25,1201,25):tr[key+(i*256,)].append(st.mean(float(x['sampled_reward']) for x in logs[i-25:i]))
    for r in rows(OUT/'validation.csv'):verify_stats(r,val.pop((r['observation'],r['method'],r['metric'],int(r['steps']))))
    for r in rows(OUT/'sampled.csv'):verify_stats(r,tr.pop((r['observation'],r['method'],int(r['steps']))))
    assert not val and not tr
    for p,h in read_json(OUT/'figure_sources.json').items():assert digest(Path(p))==h
    png=list((OUT/'figures').glob('*.png'));assert len(png)==11
    for p in png:
        with Image.open(p) as im:im.verify()
        assert p.with_suffix('.pdf').read_bytes().startswith(b'%PDF')
    seal(4,figures=len(png),tables={p.name:len(rows(p)) for p in OUT.glob('*.csv')})
if __name__=='__main__':audit()
