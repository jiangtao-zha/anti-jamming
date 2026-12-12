"""Recompute aggregate metrics and recovery eligibility from the verified test rows."""
from scripts.chapter4.analyze_scheme_d_gru_cppo_v4 import *
from PIL import Image
import statistics as stats
def same(a,b):
    if b is None:assert a==''
    else:assert abs(float(a)-b)<1e-10,(a,b)
def audit():
    gate('test')
    source=defaultdict(list)
    for s in SEEDS:
        for r in rows(R/f'test/{s}.csv'):
            tags=[r['scenario']]
            if float(r['rate'])>0:
                tags.extend(['nonzero',f"rate{int(float(r['rate'])*100)}"])
                if int(r['block']):tags.extend(['burst','length'+r['block']])
            for tag in tags:source[r['obs'],tag,r['subset'],r['method'],s].append(r)
    grouped=defaultdict(list)
    for r in rows(OUT/'seed.csv'):
        k=r['obs'],r['scope'],r['subset'],r['method']
        a=source.pop((*k,int(r['seed'])))
        for f in FIELDS:same(r[f],stats.mean(float(t[f]) for t in a))
        same(r['reward'],float(r['gain'])+float(r['fixed']))
        grouped[k].append(r)
    assert not source
    for (o,sc,sub,m),rs in grouped.items():
        assert [int(r['seed']) for r in rs]==SEEDS
        p=m[0]+'_' if m[0] in 'ACD' else ''
        for j,r in enumerate(rs):
            def reward(t):return float(grouped[o,sc,sub,t][j]['reward'])
            f=reward(p+'full');z=reward(p+'zero');value=reward(m)
            same(r['loss'],f-value);same(r['denominator'],f-z)
            same(r['recovery'],(value-z)/(f-z) if f>z else None)
            if sc=='complete_00_0':assert value==f
    def verify(r,key,a):
        same(r[key+'_mean'],stats.mean(a) if a else None);same(r[key+'_sd'],stats.stdev(a) if len(a)>1 else None)
        same(r[key+'_minimum'],min(a) if a else None);same(r[key+'_n'],len(a));same(r[key+'_positive'],sum(t>0 for t in a))
    def pick(r):return grouped[r['obs'],r['scope'],r['subset'],r['method']]
    sums=rows(OUT/'summary.csv')
    assert len(sums)==len(grouped)
    for r in sums:
        for k in (*FIELDS,'full','zero','loss','denominator','recovery'):
            verify(r,k,[float(t[k]) for t in pick(r) if t[k]!=''])
        d=float(r['denominator_mean'])
        same(r['ratio_of_means'],(float(r['reward_mean'])-float(r['zero_mean']))/d if d>0 else None)
    paired=rows(OUT/'paired.csv')
    for r in paired:
        m=r['method'];ref=r['reference'];p=m+'_' if m in ('A','C','D') else ''
        other=m+'_empty' if ref=='empty' else (p if ref.startswith('own') else '')+ref.split('_')[1]
        for k in FIELDS:
            a=[float(x[k])-float(y[k]) for x,y in zip(pick(r),pick(r|dict(method=other)))]
            verify(r,k,a)
            if k=='reward':
                for s,t in zip(SEEDS,a):same(r[f'delta_{s}'],t)
    for p,h in read_json(OUT/'figure_sources.json').items():assert digest(Path(p))==h
    images=list((OUT/'figures').glob('*.png'));assert len(images)==6
    for p in images:
        with Image.open(p) as im:im.verify()
        assert p.with_suffix('.pdf').read_bytes().startswith(b'%PDF')
    seal(OUT,summary=len(sums),pairs=len(paired),figures=6)
if __name__=='__main__':audit()
