"""Summarize the verified Scheme D office experiment and make eight data-driven figures."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

from scripts.agent_workflow import digest, read_json, require, write_json
from scripts.benchmark_ticket_routing import write_csv
from scripts.chapter4 import scheme_d_gru_cppo_v1 as s

METRICS=('state_accuracy','route_accuracy','completion','reward','fixed_reward','budget_only_gain','budget_minutes',
         'parameter_abs_gap_minutes_correct','theory_gap_realized','theory_gap_expected','feature_mse','p_correct')
SEEDS=tuple(i for i,_ in s.PAIRS)
KEY=('observation','method','subset')
CONDITION_KEYS=(*KEY,'scenario','mode','rate','block')
RATE_KEYS=(*KEY,'rate')
BURST_KEYS=(*KEY,'block')
CONTRASTS=(('zero','full'),('locf','full'),('gru','full'),('task_gru','full'),('markov','full'),
           ('gru','zero'),('gru','locf'),('task_gru','zero'),('task_gru','locf'),('task_gru','gru'),('task_gru','markov'))
LABELS={'full':'Full CPPO','zero':'Zero fill','locf':'Last valid','gru':'GRU','task_gru':'Task-aware GRU','markov':'Markov filter'}
COLORS={'full':'#273849','zero':'#A5A9AF','locf':'#CF8C34','gru':'#4685BD','task_gru':'#087F65','markov':'#9062AD'}
OBS_TITLE={'partial':'Partial outage (category visible)','complete':'Complete outage (category hidden)'}
FIGURES=('01_environment_model_consistency','02_gru_training_validation','03_accuracy_by_missing_rate',
         '04_reward_by_missing_rate','05_burst_length','06_continuous_parameter_gain',
         '07_state_switch_performance','08_seed_stability')


def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def typed(raw):
    row=dict(raw)
    for k,v in raw.items():
        if k in ('seed','path','block','n','correct_n','missing_n','test_n','cases','seeds','positive_reward_seeds','worst_reward_seed') or k.endswith('_n_seeds') or k.endswith('_positive_seeds'):
            row[k]=int(v) if v!='' else None
        elif k=='rate' or k in METRICS or k.startswith('delta_') or any(k.endswith(x) for x in ('_mean','_sd','_min','_max')):
            row[k]=float(v) if v!='' else None
    return row


def source_rows(folder):
    rows=[typed(r) for stage in (2,3) for r in read(folder/f'stage{stage}'/'metrics.csv')]
    keys=[(r['seed'],r['observation'],r['method'],r['scenario'],r['subset']) for r in rows]
    require(len(set(keys))==len(rows)==6480,'Source rows missing or duplicated')
    return rows


def grouped(rows,keys):
    result=defaultdict(list)
    for r in rows: result[tuple(r[k] for k in keys)].append(r)
    return result


def avg(values):
    present=[x for x in values if x is not None]
    return float(np.mean(present)) if present else None


def describe(values,metric):
    valid=[v for v in values if v is not None]
    return {f'{metric}_mean':float(np.mean(valid)) if valid else None,
            f'{metric}_sd':float(np.std(valid,ddof=1)) if len(valid)>1 else None,
            f'{metric}_min':float(min(valid)) if valid else None,
            f'{metric}_max':float(max(valid)) if valid else None,
            f'{metric}_n_seeds':len(valid)}


def within_seed(rows,keys):
    output=[]
    for key,g in grouped(rows,('seed',*keys)).items():
        output.append(dict(zip(('seed',*keys),key,strict=True))|{'cases':len(g)}|
                      {m:avg([r[m] for r in g]) for m in METRICS})
    return output


def across_seeds(rows,keys):
    per=within_seed(rows,keys);output=[]
    for key,g in grouped(per,keys).items():
        require({r['seed'] for r in g}==set(SEEDS),'A seed was omitted')
        require(len({r['cases'] for r in g})==1,'Unequal case counts across seeds')
        result=dict(zip(keys,key,strict=True))|{'seeds':len(g),'cases':g[0]['cases'],
                 'worst_reward_seed':min(g,key=lambda r:r['reward'])['seed']}
        for m in METRICS:result.update(describe([r[m] for r in g],m))
        output.append(result)
    return output


def paired_seed_rows(seed_rows):
    index={(r['seed'],r['observation'],r['method'],r['subset']):r for r in seed_rows};out=[]
    for seed in SEEDS:
        for obs in s.OBS:
            for subset in sorted({r['subset'] for r in seed_rows}):
                for a,b in CONTRASTS:
                    left=index[seed,obs,a,subset];right=index[seed,obs,b,subset]
                    row={'seed':seed,'observation':obs,'subset':subset,'method':a,'reference':b,'cases':left['cases']}
                    for m in METRICS:row['delta_'+m]=(left[m]-right[m]) if left[m] is not None and right[m] is not None else None
                    np.testing.assert_allclose(row['delta_reward'],row['delta_fixed_reward']+row['delta_budget_only_gain'],rtol=0,atol=1e-12)
                    out.append(row)
    return out


def paired_summary(pairs):
    out=[];keys=('observation','subset','method','reference')
    for key,g in grouped(pairs,keys).items():
        row=dict(zip(keys,key,strict=True))|{'seeds':len(g),'cases':g[0]['cases']}
        require(len(g)==5,'Missing pair')
        for m in METRICS:
            name='delta_'+m;values=[r[name] for r in g]
            row.update(describe(values,name));row[name+'_positive_seeds']=sum(v is not None and v>0 for v in values)
        out.append(row)
    return out


def lookup(rows,**where):
    found=[r for r in rows if all(r.get(k)==v for k,v in where.items())]
    require(len(found)==1,f'Missing or duplicate aggregation: {where}')
    return found[0]


def summary_data(folder,overall,rates,seed_rows,paired):
    replay=[typed(r) for r in read(folder/'stage1'/'v7_reproduction.csv')]
    rewards=[float(r['replay_reward']) for r in replay]
    fields=('reward_mean','reward_sd','reward_min','worst_reward_seed','route_accuracy_mean','state_accuracy_mean','completion_mean',
            'budget_only_gain_mean','parameter_abs_gap_minutes_correct_mean','theory_gap_expected_mean','fixed_reward_mean')
    def values(r):return {k:r[k] for k in fields}
    return {'task_id':s.TASK,'run_id':s.RUN_ID,'input_version':s.BASE,'scope':'independent synthetic office tickets only',
            'v7_reproduction':{'steps_per_seed':16384,'reward_mean':float(np.mean(rewards)),'reward_sd':float(np.std(rewards,ddof=1)),
                               'reward_min':float(min(rewards)),'route_accuracy':1.0,'completion_mean':float(np.mean([float(r['completion']) for r in replay]))},
            'nonzero_conditions':{obs:{subset:{m:values(lookup(overall,observation=obs,method=m,subset=subset)) for m in s.METHODS}
                                       for subset in ('all','missing','missing_switch','missing_stay')} for obs in s.OBS},
            'rate50':{obs:{m:values(lookup(rates,observation=obs,method=m,subset='all',rate=.5)) for m in s.METHODS} for obs in s.OBS},
            'task_vs_plain':{obs:{subset:lookup(paired,observation=obs,subset=subset,method='task_gru',reference='gru')
                                  for subset in ('all','missing','missing_switch','missing_stay')} for obs in s.OBS},
            'seed_count':5,'holdout_unique_episodes':s.TEST_EPISODES,'mask_schedule_repeats':s.TEST_REPEATS,
            'fitted_grus':len(read(folder/'stage3'/'selected_validation.csv')),'evaluation_decision_count':sum(int(r['test_n']) for stage in (2,3) for r in read(folder/f'stage{stage}'/'metrics.csv') if r['subset']=='all'),
            'scientific_status':'see stage4/verification.json; no required superiority threshold'}


def configure_plot():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,'axes.labelsize':10,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'axes.axisbelow':True,
                         'grid.color':'#DCE2E7','grid.alpha':.8,'grid.linewidth':.65,'legend.frameon':False,
                         'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white'})


def finish(fig,folder,name,legend=False):
    if legend:
        handles=[Line2D([0],[0],color=COLORS[m],marker='o',linewidth=2,label=LABELS[m]) for m in s.METHODS]
        fig.legend(handles=handles,loc='lower center',ncol=3,fontsize=9,bbox_to_anchor=(.5,.015))
        fig.tight_layout(rect=(0,.10,1,.94))
    else:fig.tight_layout(rect=(0,0,1,.92))
    for suffix in ('png','pdf'):fig.savefig(folder/f'{name}.{suffix}',dpi=170,bbox_inches='tight')
    plt.close(fig)


def lines(ax,rows,obs,xs,key,metric,subset,mult=1):
    for method in s.METHODS:
        g=[lookup(rows,observation=obs,method=method,subset=subset,**{key:x}) for x in xs]
        y=np.array([r[metric+'_mean'] for r in g])*mult;sd=np.array([r[metric+'_sd'] for r in g])*mult
        xx=np.asarray(xs)*(100 if key=='rate' else 1)
        ax.plot(xx,y,label=LABELS[method],color=COLORS[method],linewidth=2,marker='o',markersize=4,ls='--' if method=='full' else '-')
        ax.fill_between(xx,y-sd,y+sd,color=COLORS[method],alpha=.09,linewidth=0)
    ax.set_xticks(np.asarray(xs)*(100 if key=='rate' else 1));ax.set_xlabel('Missing rate (%)' if key=='rate' else 'Burst length (steps)')
    if metric=='route_accuracy':ax.set_ylabel('Correct route (%)');ax.set_ylim(-2,105)
    else:ax.set_ylabel('Mean composite reward')


def plot_all(folder,dest,overall,rate,burst,seed_rows,paired):
    configure_plot();figs=dest/'figures';figs.mkdir(exist_ok=True)
    stage1=read_json(folder/'stage1'/'environment_check.json');original=read_json(s.ARCH/'environment_check.json')
    a=np.asarray(original['scheme_d_kernel']['matrix']);b=np.asarray(stage1['kernel']['matrix']);replay=read(folder/'stage1'/'v7_reproduction.csv')
    fig,axes=plt.subplots(1,3,figsize=(12.6,4.0),gridspec_kw={'width_ratios':[1,1,1.1]})
    for ax,mat,title in [(axes[0],a,'V7 transition matrix'),(axes[1],np.abs(b-a),'Absolute matrix difference')]:
        im=ax.imshow(mat,vmin=0,vmax=1 if ax is axes[0] else 1e-12,cmap='Blues',aspect='equal');ax.grid(False);ax.set_title(title)
        ax.set_xlabel('Next combination state');ax.set_ylabel('Current combination state');ax.set_xticks([0,4,9,14]);ax.set_yticks([0,4,9,14])
        if ax is axes[0]:fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
        else:ax.text(.5,.5,f'Maximum absolute error\n{np.max(mat):.1e}',transform=ax.transAxes,ha='center',va='center',color='#273849',fontsize=11,bbox={'facecolor':'white','edgecolor':'#DCE2E7','pad':7})
    x=np.arange(len(replay));axes[2].plot(x,[float(r['archived_reward']) for r in replay],'o-',color='#273849',label='Archived V7');axes[2].plot(x,[float(r['replay_reward']) for r in replay],'x--',color='#087F65',label='Reloaded')
    axes[2].set_xticks(x,[r['seed'] for r in replay]);axes[2].set_xlabel('CPPO initialization seed');axes[2].set_ylabel('Mean reward');axes[2].legend(fontsize=8);axes[2].set_title('Original 16,384-step holdout')
    fig.suptitle(f'Identical environment and frozen models | {stage1["source_count"]}/18 sources · {len(stage1["v6_replayed_trajectory_files"])}/6 tracks · {stage1["model_count"]}/5 models',fontsize=13)
    finish(fig,figs,FIGURES[0])
    train=read(folder/'stage3'/'training.csv'); palette=plt.get_cmap('tab10').colors
    fig,axes=plt.subplots(1,3,figsize=(13.0,4.4))
    for ax,obs in zip(axes,('shared','partial','complete'),strict=True):
        for i,seed in enumerate(SEEDS):
            g=[r for r in train if r['observation']==obs and int(r['seed'])==seed];e=np.array([int(r['epoch']) for r in g]);tr=np.array([float(r['train_loss']) for r in g]);va=np.array([float(r['validation_loss']) for r in g]);best=int(g[-1]['selected_epoch'])
            ax.plot(e,tr,color=palette[i],alpha=.55,ls=':',lw=1.3);ax.plot(e,va,color=palette[i],lw=1.7,label=str(seed));ax.plot(best,va[best-1],'o',color=palette[i],ms=4)
        ax.set_title({'shared':'Ordinary GRU · MSE','partial':'Task-aware · partial','complete':'Task-aware · complete'}[obs]);ax.set_xlabel('Epoch');ax.set_ylabel('Training / validation loss');ax.legend(title='Seed',ncol=2,fontsize=7)
    fig.suptitle('GRU validation-selected convergence · dotted training, solid validation, dot selected epoch',fontsize=13);finish(fig,figs,FIGURES[1])
    for metric,name,title in [('route_accuracy',FIGURES[2],'Correct route vs missing rate'),('reward',FIGURES[3],'Composite reward vs missing rate')]:
        fig,axes=plt.subplots(1,2,figsize=(11.5,5.3),sharey=True)
        for ax,obs in zip(axes,s.OBS,strict=True):lines(ax,rate,obs,[0.,.1,.3,.5],'rate',metric,'all',100 if metric=='route_accuracy' else 1);ax.set_title(OBS_TITLE[obs])
        fig.suptitle(title+' · all steps, mean ± seed SD',fontsize=13);finish(fig,figs,name,True)
    fig,axes=plt.subplots(2,2,figsize=(11.5,8.0),sharex='col')
    for j,obs in enumerate(s.OBS):
        lines(axes[0,j],burst,obs,[1,2,4,8],'block','route_accuracy','missing',100);axes[0,j].set_title(OBS_TITLE[obs]);lines(axes[1,j],burst,obs,[1,2,4,8],'block','reward','missing')
    fig.suptitle('Separated bursts · missing steps, three nonzero rates equally weighted',fontsize=13);finish(fig,figs,FIGURES[4],True)
    fig,axes=plt.subplots(2,2,figsize=(12,7.0))
    for j,obs in enumerate(s.OBS):
        for i,(metric,ylabel) in enumerate([('budget_only_gain','Same-route budget reward gain'),('parameter_abs_gap_minutes_correct','Absolute optimum gap (minutes)')]):
            ax=axes[i,j];g=[lookup(overall,observation=obs,method=m,subset='missing') for m in s.METHODS];x=np.arange(6)
            ax.bar(x,[r[metric+'_mean'] if r[metric+'_mean'] is not None else np.nan for r in g],yerr=[r[metric+'_sd'] or 0 for r in g],color=[COLORS[m] for m in s.METHODS],capsize=3,alpha=.9)
            ax.axhline(0,color='#273849',lw=.8);ax.set_xticks(x,[LABELS[m] for m in s.METHODS],rotation=23,ha='right',fontsize=8);ax.set_ylabel(ylabel)
            if i==0:ax.set_title(OBS_TITLE[obs])
    fig.suptitle('Continuous decisions · same-route counterfactual and correct-route optimum gap (missing steps)',fontsize=12);finish(fig,figs,FIGURES[5])
    fig,axes=plt.subplots(2,2,figsize=(11.8,7.4))
    for j,obs in enumerate(s.OBS):
        for i,metric in enumerate(('route_accuracy','reward')):
            ax=axes[i,j];mult=100 if metric=='route_accuracy' else 1
            for k,m in enumerate(s.METHODS):
                g=[lookup(overall,observation=obs,method=m,subset=part) for part in ('missing_switch','missing_stay')];xx=np.arange(2)+(k-2.5)*.125
                ax.bar(xx,[r[metric+'_mean']*mult for r in g],width=.12,yerr=[r[metric+'_sd']*mult for r in g],color=COLORS[m],capsize=2)
            ax.set_xticks([0,1],['Switch','Stay']);ax.set_ylabel('Correct route (%)' if i==0 else 'Mean reward')
            if i==0:ax.set_ylim(0,108);ax.set_title(OBS_TITLE[obs])
    fig.suptitle('State transition vs persistence · masked steps only, nonzero cases',fontsize=13);finish(fig,figs,FIGURES[6],True)
    fig,axes=plt.subplots(2,2,figsize=(11.8,7.1),sharex='col')
    for j,obs in enumerate(s.OBS):
        ax=axes[0,j]
        for m in s.METHODS:
            g=[lookup(seed_rows,seed=seed,observation=obs,method=m,subset='all') for seed in SEEDS];ax.plot(SEEDS,[r['reward'] for r in g],marker='o',color=COLORS[m],lw=1.8,ms=4,ls='--' if m=='full' else '-')
        ax.set_title(OBS_TITLE[obs]);ax.set_ylabel('All-step reward')
        ax=axes[1,j];g=[lookup(paired,seed=seed,observation=obs,method='task_gru',reference='gru',subset='missing') for seed in SEEDS];y=[r['delta_reward'] for r in g]
        ax.bar(SEEDS,y,color=[COLORS['task_gru'] if v>=0 else '#B65858' for v in y]);ax.axhline(0,color='#273849',lw=.8);ax.set_xticks(SEEDS);ax.set_xlabel('Initialization seed');ax.set_ylabel('Task GRU − GRU reward\n(masked steps)')
    fig.suptitle('Five frozen CPPO pairs · no seed removed',fontsize=13);finish(fig,figs,FIGURES[7],True)
    sources=[(folder/'stage1'/'environment_check.json',s.ARCH/'environment_check.json',folder/'stage1'/'v7_reproduction.csv'),
             (folder/'stage3'/'training.csv',),(dest/'rate_summary.csv',),(dest/'rate_summary.csv',),(dest/'burst_summary.csv',),
             (dest/'overall_summary.csv',),(dest/'overall_summary.csv',),(dest/'seed_summary.csv',dest/'paired_by_seed.csv')]
    write_json(dest/'figures_manifest.json',{name:{'sources':{str(p):digest(p) for p in src},'files':{
        str(figs/f'{name}.{ext}'):digest(figs/f'{name}.{ext}') for ext in ('png','pdf')}} for name,src in zip(FIGURES,sources,strict=True)})


def verify_outputs(folder):
    """Independently reduce the verified metric rows for every reported group."""
    dest=folder/'stage4';raw=source_rows(folder);nonzero=[r for r in raw if r['rate']>0];braw=[r for r in raw if r['mode']=='burst']
    specs={'condition_summary.csv':(raw,CONDITION_KEYS),'rate_summary.csv':(raw,RATE_KEYS),
           'burst_summary.csv':(braw,BURST_KEYS),'overall_summary.csv':(nonzero,KEY)}
    count=0
    def assert_close(got,want):
        if want is None:require(got is None,'Undefined statistic changed')
        else:np.testing.assert_allclose(got,want,rtol=0,atol=1e-12)
    for file,(records,keys) in specs.items():
        expected=grouped(records,keys);out=[typed(r) for r in read(dest/file)];require(len(out)==len(expected),'Summary groups omitted')
        seen=set()
        for r in out:
            key=tuple(r[k] for k in keys);require(key not in seen,'Duplicate summary');seen.add(key);g=expected[key]
            byseed={seed:[x for x in g if x['seed']==seed] for seed in SEEDS}
            require(all(byseed.values()) and r['seeds']==5 and all(len(x)==r['cases'] for x in byseed.values()),'Seed/case count mismatch')
            rw={seed:np.mean([x['reward'] for x in xs]) for seed,xs in byseed.items()};require(r['worst_reward_seed']==min(rw,key=rw.get),'Incorrect worst seed')
            for metric in METRICS:
                vals=[]
                for seed,xs in byseed.items():
                    v=[x[metric] for x in xs if x[metric] is not None]
                    if v:vals.append(sum(v)/len(v))
                require(r[metric+'_n_seeds']==len(vals),'Defined seed count mismatch')
                assert_close(r[metric+'_mean'],np.mean(vals) if vals else None);assert_close(r[metric+'_sd'],np.std(vals,ddof=1) if len(vals)>1 else None)
                assert_close(r[metric+'_min'],min(vals) if vals else None);assert_close(r[metric+'_max'],max(vals) if vals else None)
            count+=1
    seed=[typed(x) for x in read(dest/'seed_summary.csv')];seedmap={(r['seed'],r['observation'],r['method'],r['subset']):r for r in seed}
    for key,g in grouped(nonzero,('seed',*KEY)).items():
        r=seedmap[key];require(r['cases']==len(g),'Incorrect per-seed case count')
        for m in METRICS:assert_close(r[m],avg([x[m] for x in g]))
    pairs=[typed(x) for x in read(dest/'paired_by_seed.csv')];pairmap=grouped(pairs,('observation','subset','method','reference'));require(len(pairs)==5*len(s.OBS)*7*len(CONTRASTS),'Paired coverage incomplete')
    for r in pairs:
        left=seedmap[r['seed'],r['observation'],r['method'],r['subset']];right=seedmap[r['seed'],r['observation'],r['reference'],r['subset']]
        for m in METRICS:assert_close(r['delta_'+m], None if left[m] is None or right[m] is None else left[m]-right[m])
        assert_close(r['delta_reward'],r['delta_fixed_reward']+r['delta_budget_only_gain'])
    for r in [typed(x) for x in read(dest/'paired_summary.csv')]:
        g=pairmap[r['observation'],r['subset'],r['method'],r['reference']];require(len(g)==5 and r['seeds']==5,'Pair seed count differs')
        for m in METRICS:
            k='delta_'+m;values=[x[k] for x in g if x[k] is not None]
            assert_close(r[k+'_mean'],np.mean(values) if values else None);assert_close(r[k+'_sd'],np.std(values,ddof=1) if len(values)>1 else None)
            assert_close(r[k+'_min'],min(values) if values else None);assert_close(r[k+'_max'],max(values) if values else None)
            require(r[k+'_positive_seeds']==sum(x>0 for x in values) and r[k+'_n_seeds']==len(values),'Paired sign count differs')
    fman=read_json(dest/'figures_manifest.json');require(tuple(fman)==FIGURES,'Incorrect figure list')
    for name,meta in fman.items():
        for path,sha in (meta['sources']|meta['files']).items():require(digest(Path(path))==sha,'Figure or source changed')
        with Image.open(dest/'figures'/f'{name}.png') as image:
            require(image.width>1000 and image.height>500,'Figure too small');image.verify()
        require((dest/'figures'/f'{name}.pdf').read_bytes().startswith(b'%PDF-'),'Invalid PDF')
    summary=read_json(dest/'summary.json');require(summary['seed_count']==5 and summary['fitted_grus']==15 and summary['evaluation_decision_count']==sum(r['test_n'] for r in raw if r['subset']=='all'),'Summary coverage incorrect')
    for obs in s.OBS:
        for subset in ('all','missing','missing_switch','missing_stay'):
            for m in s.METHODS:
                ref=next(x for x in map(typed,read(dest/'overall_summary.csv')) if x['observation']==obs and x['subset']==subset and x['method']==m)
                for key,val in summary['nonzero_conditions'][obs][subset][m].items():assert_close(val,ref[key])
    return [f'{count} aggregation rows recomputed from 6480 verified metric rows','all five seed results, 11 paired contrasts; budget/route difference identity','summary values match underlying table','8 PNG and 8 PDF figures validated, source and file fingerprints recorded']


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path);a=parser.parse_args();folder=a.run;dest=s.new_stage(folder,4)
    allrows=source_rows(folder);nonzero=[r for r in allrows if r['rate']>0];burstrows=[r for r in allrows if r['mode']=='burst']
    conditions=across_seeds(allrows,CONDITION_KEYS);rate=across_seeds(allrows,RATE_KEYS);burst=across_seeds(burstrows,BURST_KEYS);overall=across_seeds(nonzero,KEY)
    seed_rows=within_seed(nonzero,KEY);pairs=paired_seed_rows(seed_rows);paired=paired_summary(pairs)
    for file,rows in [('condition_summary.csv',conditions),('rate_summary.csv',rate),('burst_summary.csv',burst),('overall_summary.csv',overall),('seed_summary.csv',seed_rows),('paired_by_seed.csv',pairs),('paired_summary.csv',paired)]:write_csv(dest/file,rows)
    write_json(dest/'summary.json',summary_data(folder,overall,rate,seed_rows,paired))
    plot_all(folder,dest,overall,rate,burst,seed_rows,pairs)
    print('Stage 4: seven summary and paired tables; eight PNG/PDF figures.',flush=True)

if __name__=='__main__':main()
