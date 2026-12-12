"""Seed-first statistics; separate deterministic validation, sampled training and holdout."""
from scripts.chapter4.evaluate_scheme_d_gru_cppo_v3 import *
from collections import defaultdict
from itertools import combinations
OUT=R/'stage4'
SEEDS=[a for a,_ in PAIRS]
OBS3=(*OBS,'combined')
FIELDS='reward route_accuracy completion budget_only_gain fixed_reward theory_gap_expected parameter_abs_gap_minutes_correct state_accuracy'.split()
def avg(a):return float(np.mean(a))
def stats(a):
    return dict(mean=avg(a),sd=float(np.std(a,ddof=1)),worst=float(min(a)),worst_seed=SEEDS[int(np.argmin(a))])
def buckets(r):
    rate=float(r['rate']);sub=r['subset']
    if rate==0:return ['rate0'] if sub=='all' else []
    if sub!='all':return [sub] if sub in ('missing','missing_switch','observed') else []
    return ['all','rate'+str(round(rate*100))]+(['burst'+r['block']] if r['mode']=='burst' else ['random'])
def test_summary():
    groups=defaultdict(list)
    for seed in SEEDS:
        for r in rows(DEST/f'{seed}.csv'):
            for scope in buckets(r):
                groups[seed,r['observation'],r['method'],scope].append(r)
    out=[];summary=[];paired=[];scores={}
    for obs in OBS3:
        for scope in sorted({k[-1] for k in groups}):
            for name in METHODS:
                item=dict(observation=obs,scope=scope,method=name)
                vals=[]
                for seed in SEEDS:
                    rec=[r for o in (OBS if obs=='combined' else [obs]) for r in groups[seed,o,name,scope]]
                    a={k:avg([float(r[k]) for r in rec if r[k]!='']) for k in FIELDS}
                    vals.append(a);out.append(item|dict(seed=seed)|a)
                for k in FIELDS:
                    data=scores[obs,scope,name,k]=np.array([a[k] for a in vals])
                    item.update({k+'_'+t:z for t,z in stats(data).items()})
                summary.append(item)
            for ck in ['selected','final']:
                for left,right in combinations([m+'_'+ck for m in MODES]+['A0'],2):
                    for k in ('reward','budget_only_gain','route_accuracy'):
                        d=scores[obs,scope,left,k]-scores[obs,scope,right,k]
                        paired.append(dict(observation=obs,scope=scope,left=left,right=right,metric=k,positive=int((d>0).sum()),tie=int((d==0).sum()),**stats(d))|{f'delta_{s}':x for s,x in zip(SEEDS,d)})
    for name,a in [('paired',paired),('seed',out),('summary',summary)]:write_csv(OUT/(name+'.csv'),a)
    return scores
def drawdown(a):return max(np.maximum.accumulate(a)-a)
def training():
    logs=[];curves={};samples={};t=np.array(CHECKPOINTS)
    history=rows(v.OLD/'stage3/selected_validation.csv')
    old=v1.arrays(v.OLD/'stage2/trajectories_and_masks.npz')
    for obs in OBS:
        for m in MODES:
            for seed,path in PAIRS:
                d=fit_dir(R/'stage2',seed,obs,m);r=read_json(d/'receipt.json')
                a=rows(d/'validation.csv');b=rows(d/'training.csv')
                for k in ('reward','route_accuracy','budget_only_gain','completion'):
                    curves[obs,m,seed,k]=np.array([float(q['nonzero_'+k]) for q in a])
                samples[obs,m,seed]=np.array([float(q['sampled_reward']) for q in b])
                y=curves[obs,m,seed,'reward'];ix=np.flatnonzero(y>=.55)
                h=next(z for z in history if int(z['seed'])==seed and z['observation']==obs)
                epochs=int(h['epochs']) if m=='E' else 0;n=int(old[f'train_{path}_mask'].sum())
                logs.append(dict(observation=obs,method=m,seed=seed,initial=y[0],gain_per_10k_first100=(y[10]-y[0])*1e4/25600,
                    threshold_steps=int(t[ix[0]]*256) if len(ix) else 'NA',peak=y.max(),selected_batch=r['selected_update'],last=y[-1],
                    mid_drop=drawdown(y[(t>=400)&(t<=800)]),late_drop=drawdown(y[t>=800]),peak_loss=y.max()-y[-1],
                    fit_seconds=r['seconds'],validation_seconds=r['validation_seconds'],aux_forward_seconds=r['aux_forward_seconds'],
                    aux_samples=r['supervised_samples'],aux_presentations=r['supervised_samples']*3,env_steps=r['steps'],adam=r['adam_steps'],
                    historical_CPPO_steps=48000 if m in 'DE' else 0,historical_CPPO_adam=18000 if m in 'DE' else 0,
                    historical_GRU_epochs=epochs,historical_GRU_samples=n*epochs,historical_GRU_adam=((n+255)//256)*epochs,
                    historical_GRU_seconds=float(h['seconds']) if epochs else 0,
                    **{f'stage{j+1}_seconds':z['seconds'] for j,z in enumerate(r['stages'])},
                    **{f'val_{i}':y[CHECKPOINTS.index(i)] for i in (0,100,200,400,800,1200)}))
    write_csv(OUT/'cost_and_stability.csv',logs)
    val=[];sam=[]
    for obs in OBS:
        for m in MODES:
            for k in ('reward','route_accuracy','budget_only_gain','completion'):
                for step,z in zip(t,np.stack([curves[obs,m,s,k] for s in SEEDS]).T):
                    val.append(dict(observation=obs,method=m,metric=k,steps=int(step*256),**stats(z)))
            for i,z in enumerate(np.stack([samples[obs,m,s].reshape(-1,25).mean(1) for s in SEEDS]).T):
                sam.append(dict(observation=obs,method=m,steps=(i+1)*6400,**stats(z)))
    write_csv(OUT/'validation.csv',val);write_csv(OUT/'sampled.csv',sam)
    return logs,curves,samples

def figures(scores,logs,curves,samples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,'axes.titleweight':'bold','text.color':'#172b46','axes.labelcolor':'#172b46','axes.edgecolor':'#c4cedb'})
    root=OUT/'figures';root.mkdir(exist_ok=True)
    colors=dict(zip(MODES,['#3265ba','#ac5ca5','#009579','#ce6a0b','#505967']))
    label=dict(zip(MODES,['A  Joint','B  Staged','C  Joint + MSE','D  CPPO init','E  Both init']))
    def axes(title):
        fig,axs=plt.subplots(1,2,figsize=(11,4.9),sharey=True)
        fig.subplots_adjust(left=.083,bottom=.285,top=.80,right=.975,wspace=.12)
        fig.suptitle(title,x=.05,y=.97,ha='left',size=16,weight='bold')
        for a,t in zip(axs,['Partial loss','Whole-frame loss']):
            a.set_title(t,loc='left',fontsize=11);a.grid(axis='y',alpha=.23);a.set_axisbelow(True)
        return fig,axs
    def save(fig,axs,key,legend=True,note=''):
        if legend:fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.095),ncol=5,frameon=False)
        fig.text(.05,.042,note or 'D / E inherit 48k CPPO steps. E also inherits V1 GRU training. C uses 86,400 auxiliary targets per fit (3 passes).',size=9,color='#495b73')
        for ext in ('png','pdf'):fig.savefig(root/(key+'.'+ext),dpi=165)
        plt.close(fig)
    for key,title,modes,metric in [
        ('01_sampled','Sampled training reward   /   25-batch windows',MODES,'sampled'),
        ('02_scratch','Validation reward   /   random initialization','ABC','reward'),
        ('03_init','Validation reward   /   same PPO objective, different starts','ADE','reward'),
        ('04_accuracy','Validation   /   correct discrete action',MODES,'route_accuracy'),
        ('05_gain','Validation   /   same-action continuous gain',MODES,'budget_only_gain'),
        ('10_validation','Validation reward   /   all five methods',MODES,'reward')]:
        fig,axs=axes(title)
        for ax,o in zip(axs,OBS):
            for m in modes:
                if metric=='sampled':
                    x=np.arange(25,1201,25);y=np.stack([samples[o,m,s].reshape(-1,25).mean(1) for s in SEEDS])
                else:
                    x=np.array(CHECKPOINTS);y=np.stack([curves[o,m,s,metric] for s in SEEDS])
                ax.plot(x*.256,y.mean(0),lw=2,c=colors[m],label=label[m])
            if 'B' in modes:
                for i in [400,800]:ax.axvline(i*.256,ls=':',color='#91a0b5')
            ax.set_xlabel('Additional interactions (thousands)')
            if metric=='route_accuracy':ax.yaxis.set_major_formatter(PercentFormatter(1))
        save(fig,axs,key)
    for key,title,scopes,xlabel in [('06_rates','Final checkpoint test reward   /   missing rate',['rate0','rate10','rate30','rate50'],'Missing rate (%)'),('11_burst','Final checkpoint test reward   /   burst length',['burst1','burst2','burst4','burst8'],'Consecutive missing steps')]:
        fig,axs=axes(title)
        for ax,o in zip(axs,OBS):
            for m in MODES:
                ax.plot([int(z[4:] if z.startswith('rate') else z[5:]) for z in scopes],[avg(scores[o,z,m+'_final','reward']) for z in scopes],marker='o',color=colors[m],label=label[m])
            ax.set_xlabel(xlabel)
        save(fig,axs,key)
    for key,title,scope in [('07_seeds','Independent test reward   /   five seeds and sample SD','all'),('08_full','Zero-loss test reward   /   full observation','rate0')]:
        fig,axs=axes(title)
        for ax,o in zip(axs,OBS):
            for i,m in enumerate(MODES):
                for j,ck in enumerate(['selected','final']):
                    z=scores[o,scope,m+'_'+ck,'reward'];x=i-.16+j*.32
                    ax.scatter(x+np.linspace(-.07,.07,5),z,s=14,c=colors[m],alpha=.5)
                    ax.errorbar(x,z.mean(),yerr=z.std(ddof=1),capsize=4,fmt='os'[j],mfc=['white',colors[m]][j],color=colors[m])
            ax.axhline(avg(scores[o,scope,'A0','reward']),ls='--',color='#667085')
            ax.set_xticks(range(5),list(MODES));ax.set_xlabel('Training method')
        save(fig,axs,key,False,'Open circles: validation-selected. Filled squares: final. Dots: five seeds. Whiskers: ±1 SD. Dashed: frozen V1 mean.')
    fig,axs=axes('Compute cost and validation threshold   /   0.55 reward')
    for ax,o in zip(axs,OBS):
        for j,m in enumerate(MODES):
            z=[r for r in logs if r['observation']==o and r['method']==m]
            hits=[r['threshold_steps'] for r in z if r['threshold_steps']!='NA']
            sec=avg([r['fit_seconds'] for r in z]);ax.bar(j,sec,color=colors[m],width=.68)
            ax.text(j,sec+.8,f'{len(hits)}/5\n'+(f'{np.median(hits)/1000:g}k' if hits else 'NA'),ha='center',fontsize=9)
        ax.set_xticks(range(5),list(MODES));ax.set_ylim(0,49);ax.set_xlabel('Labels: hits / 5 and median steps among hits')
    axs[0].set_ylabel('Seconds per fit, including validation')
    save(fig,axs,'09_cost')
    write_json(OUT/'figure_sources.json',v.subjects(root)|{str(p):digest(p) for p in OUT.glob('*.csv')})
if __name__=='__main__':
    gate(3);OUT.mkdir(exist_ok=True);figures(test_summary(),*training())
