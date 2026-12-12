"""Conditional, paired, equal-scenario summaries for the frozen study."""
from scripts.chapter4.scheme_d_gru_cppo_v4 import *
from collections import defaultdict
OUT=R/'analysis'
SEEDS=[p[0] for p in PAIRS]
FIELDS=('reward','accuracy','completion','fixed','gain','minutes')
def scopes(r):
    yield r['scenario']
    if int(r['index']):
        yield 'nonzero'
        yield 'rate'+str(round(float(r['rate'])*100))
        if r['mode']=='burst':
            yield 'length'+r['block']
            yield 'burst'
def summarize():
    gate('test');OUT.mkdir(exist_ok=True)
    data=defaultdict(list)
    for s in SEEDS:
        for r in rows(R/f'test/{s}.csv'):
            for scope in scopes(r):data[r['obs'],scope,r['subset'],r['method'],s].append(r)
    means={key:{k:float(np.mean([float(r[k]) for r in group])) for k in FIELDS} for key,group in data.items()}
    records=[];summary=[];pairs=[]
    for o,scope,sub,m in sorted({key[:-1] for key in data}):
        row=dict(obs=o,scope=scope,subset=sub,method=m)
        group=[]
        for s in SEEDS:
            def get(t):return means[o,scope,sub,t,s]
            a=get(m);f,z,l=map(get,controls(m));den=f['reward']-z['reward']
            item=dict(**row,seed=s,**a,full=f['reward'],zero=z['reward'],loss=f['reward']-a['reward'],denominator=den,
                recovery=(a['reward']-z['reward'])/den if den>0 else None)
            refs=dict(own_zero=z,own_locf=l,v7_zero=get('zero'),v7_locf=get('locf'),v7_full=get('full'))
            if m in CAND:refs['empty']=get(m+'_empty')
            for tag,b in refs.items():
                for k in FIELDS:item[tag+'_'+k]=a[k]-b[k]
            records.append({k:v for k,v in item.items() if not k.startswith('empty_')})
            group.append(item)
        def stats(k):
            values=[(r['seed'],r[k]) for r in group if r[k] is not None]
            arr=[z for _,z in values]
            return dict(n=len(arr),mean=float(np.mean(arr)) if arr else None,sd=float(np.std(arr,ddof=1)) if len(arr)>1 else None,
                minimum=min(arr) if arr else None,worst_seed=min(values,key=lambda q:q[1])[0] if arr else None,positive=sum(z>0 for z in arr))
        item=row.copy()
        for k in (*FIELDS,'full','zero','loss','denominator','recovery'):
            item.update({k+'_'+j:x for j,x in stats(k).items()})
        item['ratio_of_means']=(item['reward_mean']-item['zero_mean'])/item['denominator_mean'] if item['denominator_mean']>0 else None
        summary.append(item)
        if m in ('V1','A','C','D','gru','markov','locf','zero'):
            for tag in refs:
                a=dict(**row,reference=tag)
                for k in FIELDS:
                    a.update({k+'_'+j:x for j,x in stats(tag+'_'+k).items()})
                a.update({f'delta_{s}':g[tag+'_reward'] for s,g in zip(SEEDS,group)})
                pairs.append(a)
    for n,r in [('seed',records),('summary',summary),('paired',pairs)]:write_csv(OUT/(n+'.csv'),r)
    print('tables',len(records),len(summary),len(pairs))
if __name__=='__main__':summarize()
