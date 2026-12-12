"""Analyze selected checkpoints and clearly separated fixed-terminal diagnostics."""
import argparse
from collections import defaultdict
from pathlib import Path
from math import isfinite

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from PIL import Image

from scripts.agent_workflow import digest,read_json,write_json,require
from scripts.benchmark_ticket_routing import write_csv
from scripts.chapter4 import scheme_d_gru_cppo_v2 as s, analyze_scheme_d_gru_cppo_v1 as prior

METRICS=prior.METRICS;SEEDS=tuple(x[0] for x in s.PAIRS)
OBS=(*s.OBS,'combined');CP=('selected','terminal');KEY=('checkpoint','observation','method','subset')
CONTRASTS=(('A','A0'),('B','A'),('C','A'),('C','B'),('B','A0'),('C','A0'))
LABEL={'full':'Full CPPO','zero':'Zero','locf':'Last valid','gru':'Plain GRU','markov':'Markov','A0':'V1 A0','A':'A frozen','B':'B heads','C':'C end-to-end'}
COLOR={'full':'#293949','zero':'#9ca3af','locf':'#d48b35','gru':'#728faa','markov':'#a078b9','A0':'#3c786b','A':'#3b82bd','B':'#d76c43','C':'#8659ac'}
OBS_TITLE={'partial':'Partial missing','complete':'Complete missing','combined':'Equal observation average'}
FIGURES=('01_network_trainability','02_training_validation_convergence','03_reward_by_missing_rate','04_route_accuracy_by_missing_rate','05_continuous_parameter_gain','06_burst_length_performance','07_seed_stability','08_complete_observation_retention')


def read(path):return s.rows(path)
def typed(r):return prior.typed(r)
def avg(v):return prior.avg(v)
def group(rows,keys):return prior.grouped(rows,keys)
def describe(v,m):return prior.describe(v,m)
def lookup(rows,**where):
    r=[x for x in rows if all(x.get(k)==v for k,v in where.items())];require(len(r)==1,f'Missing or duplicate aggregation: {where}');return r[0]


def source(folder):
    p=folder/'stage3';a=[typed(r)|{'checkpoint':'selected'} for r in read(p/'metrics.csv')];b=[typed(r)|{'checkpoint':'terminal'} for r in read(p/'terminal_diagnostic'/'metrics.csv')];return a+b


def expanded(rows):return rows+[r|{'observation':'combined'} for r in rows]


def summarize(rows,keys):return prior.across_seeds(rows,keys)


def pair_rows(seed):
    index={(r['checkpoint'],r['seed'],r['observation'],r['method'],r['subset']):r for r in seed};out=[]
    for cp in CP:
        for obs in OBS:
            for sub in sorted({r['subset'] for r in seed}):
                for a,b in CONTRASTS:
                    for seed0 in SEEDS:
                        x=index[cp,seed0,obs,a,sub];y=index['selected' if b=='A0' else cp,seed0,obs,b,sub]
                        r={'checkpoint':cp,'seed':seed0,'observation':obs,'subset':sub,'method':a,'reference':b}
                        for m in METRICS:r['delta_'+m]=x[m]-y[m] if x[m] is not None and y[m] is not None else None
                        np.testing.assert_allclose(r['delta_reward'],r['delta_fixed_reward']+r['delta_budget_only_gain'],rtol=0,atol=1e-12);out.append(r)
    return out


def pair_summary(rows):
    keys=('checkpoint','observation','subset','method','reference');out=[]
    for key,rs in group(rows,keys).items():
        require(len(rs)==5,'Missing paired seed');rec=dict(zip(keys,key,strict=True))|{'seeds':5}
        for m in METRICS:
            name='delta_'+m;values=[x[name] for x in rs];rec.update(describe(values,name));rec[name+'_positive_seeds']=sum(x is not None and x>0 for x in values)
        out.append(rec)
    return out


def retention_rows(folder,raw):
    p=folder/'stage3';out=[]
    for cp,path in [('selected',p/'v7_retention.csv'),('terminal',p/'terminal_diagnostic/v7_retention.csv')]:
        out.extend(typed(r)|{'checkpoint':cp,'bank':'V7'} for r in read(path))
    out.extend(r|{'bank':'V2'} for r in raw if r['rate']==0 and r['subset']=='all' and r['method'] in ('A0',*s.MODES))
    return expanded(out)


def drawdown(y):return float(np.max(np.maximum.accumulate(y)-y))


STABILITY=('selected_update','first95_update','validation_initial','validation_best','validation_final','validation_final_minus_initial','validation_peak_to_final_drop','validation_drawdown','validation_mid_drawdown','validation_late_drawdown','sampled_training_reward','sampled_last100_reward','sampled_mid_drawdown','sampled_late_drawdown','full_validation_initial','full_validation_final','full_validation_delta','seconds','validation_seconds','trainable_parameters')


def training_tables(folder):
    r=folder/'stage2';receipts=read_json(r/'fit_receipts.json');stability=[];curves=[];modules=[]
    for rec in receipts:
        seed,obs,mode=rec['seed'],rec['observation'],rec['mode'];p=s.fit_dir(r,seed,obs,mode);identity={'seed':seed,'observation':obs,'method':mode}
        t=read(p/'training.csv');v=read(p/'validation.csv');tr=np.array([float(x['sampled_reward']) for x in t]);vr=np.array([float(x['nonzero_reward']) for x in v]);fv=np.array([float(x['full_reward']) for x in v]);u=np.array([int(x['update']) for x in v]);windows=tr.reshape(16,25).mean(axis=1)
        maximum=vr.max();threshold=vr[0]+.95*(maximum-vr[0]);first=int(u[np.flatnonzero(vr>=threshold-1e-15)[0]])
        st=identity|{'selected_update':rec['selected_update'],'first95_update':first,'validation_initial':float(vr[0]),'validation_best':float(maximum),'validation_final':float(vr[-1]),'validation_final_minus_initial':float(vr[-1]-vr[0]),'validation_peak_to_final_drop':float(maximum-vr[-1]),'validation_drawdown':drawdown(vr),'validation_mid_drawdown':drawdown(vr[:5]),'validation_late_drawdown':drawdown(vr[4:]),'sampled_training_reward':float(tr.mean()),'sampled_last100_reward':float(tr[-100:].mean()),'sampled_mid_drawdown':drawdown(windows[:8]),'sampled_late_drawdown':drawdown(windows[8:]),'full_validation_initial':float(fv[0]),'full_validation_final':float(fv[-1]),'full_validation_delta':float(fv[-1]-fv[0]),'seconds':rec['seconds'],'validation_seconds':rec['validation_seconds'],'trainable_parameters':rec['trainable_parameters']};stability.append(st)
        curves.extend(identity|{'kind':'sampled_training','update':25*(i+1),'reward':float(x)} for i,x in enumerate(windows));curves.extend(identity|{'kind':'deterministic_validation','update':int(step),'reward':float(x)} for step,x in zip(u,vr,strict=True))
        for name,item in rec['groups'].items():
            steps=item['optimizer_parameter_steps'];modules.append(identity|{'module':name,'allowed':item['allowed'],'parameter_count':item['initial']['count'],'nonzero_gradient_steps':item['nonzero_gradient_steps'],'max_gradient_norm':item['max_gradient_norm'],'mean_gradient_norm':item['mean_gradient_norm'],'actual_final_delta_l2':item['actual_final_delta_l2'],'actual_selected_delta_l2':item['actual_selected_delta_l2'],'initial_parameter_sha256':item['initial']['parameters'],'final_parameter_sha256':item['final']['parameters'],'selected_parameter_sha256':item['selected']['parameters'],'buffers_unchanged':item['initial']['buffers']==item['final']['buffers']==item['selected']['buffers'],'minimum_adam_steps':min(steps) if steps else 0,'maximum_adam_steps':max(steps) if steps else 0})
    return stability,curves,modules


def stability_summary(rows):
    per=defaultdict(list)
    for x in rows:
        per[x['seed'],x['observation'],x['method']].append(x);per[x['seed'],'combined',x['method']].append(x)
    m=[{'seed':k[0],'observation':k[1],'method':k[2]}|{v:avg([r[v] for r in rs]) for v in STABILITY} for k,rs in per.items()];out=[]
    for k,rs in group(m,('observation','method')).items():
        rec={'observation':k[0],'method':k[1],'seeds':len(rs)}
        for name in STABILITY:rec.update(describe([r[name] for r in rs],name))
        out.append(rec)
    return out


def curve_summary(rows):
    out=[]
    for key,rs in group(rows,('observation','method','kind','update')).items():out.append(dict(zip(('observation','method','kind','update'),key,strict=True))|describe([r['reward'] for r in rs],'reward'))
    return out


def module_summary(rows):
    out=[]
    for key,rs in group(rows,('method','module')).items():
        out.append({'method':key[0],'module':key[1],'fits':len(rs),'allowed_fits':sum(r['allowed'] for r in rs),'nonzero_gradient_fits':sum(r['nonzero_gradient_steps']>0 for r in rs),'changed_final_fits':sum(r['actual_final_delta_l2']>0 for r in rs),'changed_selected_fits':sum(r['actual_selected_delta_l2']>0 for r in rs),'buffers_unchanged_fits':sum(r['buffers_unchanged'] for r in rs),'max_final_delta_l2':max(r['actual_final_delta_l2'] for r in rs)})
    return out


def summary_json(folder,overall,paired,stability,retention,modules):
    chosen=('reward_mean','reward_sd','reward_min','worst_reward_seed','route_accuracy_mean','completion_mean','budget_only_gain_mean','parameter_abs_gap_minutes_correct_mean','theory_gap_expected_mean','fixed_reward_mean')
    def small(x):return {k:x[k] for k in chosen}
    result={'task_id':s.TASK,'run_id':s.RUN_ID,'input_version':s.BASE,'scientific_verdict':'see verification.json','selection':'primary selected checkpoint; terminal diagnostic evaluated separately with no new training','selected_at_zero':sum(x['selected_update']==0 for x in read_json(folder/'stage2'/'fit_receipts.json')),'fits':30,'training_interactions':30*s.ROLLOUTS*s.BATCH,'adam_steps':30*s.ROLLOUTS*s.PPO_EPOCHS,
            'summary':{cp:{obs:{sub:{m:small(lookup(overall,checkpoint=cp,observation=obs,method=m,subset=sub)) for m in (s.METHODS if cp=='selected' else s.MODES)} for sub in ('all','missing','missing_switch')} for obs in OBS} for cp in CP},
            'paired':{cp:{obs:{f'{a}-{b}':lookup(paired,checkpoint=cp,observation=obs,subset='all',method=a,reference=b) for a,b in CONTRASTS} for obs in OBS} for cp in CP},
            'stability':{obs:{m:lookup(stability,observation=obs,method=m) for m in s.MODES} for obs in OBS},
            'retention':{cp:{bank:{obs:{m:small(lookup(retention,checkpoint=cp,bank=bank,observation=obs,method=m,subset='all')) for m in (('A0',*s.MODES) if cp=='selected' else s.MODES)} for obs in OBS} for bank in ('V7','V2')} for cp in CP},'module_updates':modules}
    return result


def finish(fig,figdir,name,legend=None):
    if legend:
        handles=[Line2D([0],[0],color=COLOR[k],marker='o',label=LABEL[k],lw=2) for k in legend];fig.legend(handles=handles,loc='lower center',ncol=min(5,len(legend)),fontsize=8,frameon=False,bbox_to_anchor=(.5,.005));fig.tight_layout(rect=(0,.09,1,.95))
    else:fig.tight_layout(rect=(0,0,1,.95))
    for ext in ('png','pdf'):fig.savefig(figdir/f'{name}.{ext}',dpi=160,bbox_inches='tight')
    plt.close(fig)


def line(ax,x,y,sd,m,mult=1,terminal=False):
    x=np.asarray(x);y=np.asarray(y)*mult;sd=np.asarray(sd)*mult
    ax.plot(x,y,color=COLOR[m],label=LABEL[m],marker='o',ms=4,lw=2 if m in s.MODES else 1.3,ls='-' if m in s.MODES else '--')
    if m in s.MODES:ax.fill_between(x,y-sd,y+sd,color=COLOR[m],alpha=.12,linewidth=0)


def rates_line(ax,table,obs,cp,metric,key,xs,subset):
    methods=s.METHODS if cp=='selected' else ('A0','zero','markov',*s.MODES)
    for m in methods:
        ref='selected' if m not in s.MODES else cp
        g=[lookup(table,checkpoint=ref,observation=obs,method=m,subset=subset,**{key:x}) for x in xs]
        line(ax,[100*x if key=='rate' else x for x in xs],[r[metric+'_mean'] for r in g],[r[metric+'_sd'] or 0 for r in g],m,100 if metric=='route_accuracy' else 1)
    ax.set_xticks([100*x if key=='rate' else x for x in xs]);ax.set_xlabel('Missing rate (%)' if key=='rate' else 'Separated burst length');ax.set_ylabel('Correct route (%)' if metric=='route_accuracy' else 'Composite reward')
    if metric=='route_accuracy':ax.set_ylim(0,105)


def plot_all(folder,dest,rate,burst,overall,seeds,pairs,stability,curves,modules,retention):
    prior.configure_plot();figdir=dest/'figures';figdir.mkdir();sources=[]
    # Schematic, not an experimental curve: only the frozen scopes and real update counts originate from model receipts.
    fig,axes=plt.subplots(1,2,figsize=(13,6),gridspec_kw={'width_ratios':[1.2,1]});ax=axes[0];ax.set_xlim(0,10);ax.set_ylim(0,10);ax.axis('off');ax.set_title('Original office model and missing-only GRU')
    nodes=[(5,9,'Visible office signal (2 × 64)'),(5,7.5,'CNN feature extractor (256)'),(5,6,'Missing only: causal W=8 GRU, H=32'),(5,4.5,'Feature + visible category code'),(3,2.9,'Actor shared MLP'),(7.5,2.9,'Critic value MLP'),(3,1.2,'Route head + mean / scale heads')]
    for x,y,label in nodes:
        width=7.4 if y>=4.5 else 4.5 if y>2 else 5.6;ax.add_patch(FancyBboxPatch((x-width/2,y-.45),width,.9,boxstyle='round,pad=.09',facecolor='#eef4f8',edgecolor='#94a3b8'));ax.text(x,y,label,ha='center',va='center',fontsize=9)
    for a,b in [(0,1),(1,2),(2,3),(3,4),(3,5),(4,6)]:ax.annotate('',xy=(nodes[b][0],nodes[b][1]+.48),xytext=(nodes[a][0],nodes[a][1]-.48),arrowprops={'arrowstyle':'->','color':'#718096','lw':1.3})
    ax=axes[1];matrix=np.array([[int(g in s.ALLOW[m]) for m in s.MODES] for g in s.GROUPS]);from matplotlib.colors import ListedColormap
    ax.imshow(matrix,cmap=ListedColormap(['#e2e8f0','#5aa68d']),vmin=0,vmax=1,aspect='auto');ax.set_xticks(range(3),[LABEL[m] for m in s.MODES]);ax.set_yticks(range(7),['GRU','CNN feature','Actor shared','Route head','Mean head','Scale head','Critic']);ax.grid(False);ax.set_title('Allowed scope / final actual updates')
    for i,g in enumerate(s.GROUPS):
        for j,m in enumerate(s.MODES):
            row=lookup(modules,method=m,module=g);ax.text(j,i,('trainable' if matrix[i,j] else 'frozen')+f'\n{row["changed_final_fits"]}/10 changed',ha='center',va='center',fontsize=9,color='#1f2937')
    fig.suptitle('V2 trainability intervention · BatchNorm running buffers frozen in all modes',fontsize=13);finish(fig,figdir,FIGURES[0]);sources.append([dest/'module_summary.csv',folder/'stage1'/'config.json'])
    fig,ax=plt.subplots(2,2,figsize=(12,7.5))
    for j,obs in enumerate(s.OBS):
        for i,kind in enumerate(('sampled_training','deterministic_validation')):
            for m in s.MODES:
                g=sorted([r for r in curves if r['observation']==obs and r['method']==m and r['kind']==kind],key=lambda r:r['update']);line(ax[i,j],[r['update'] for r in g],[r['reward_mean'] for r in g],[r['reward_sd'] for r in g],m)
            ax[i,j].set_title(OBS_TITLE[obs]+' · '+('sampled training (25-rollout windows)' if i==0 else 'independent validation'));ax[i,j].set_xlabel('Rollout update');ax[i,j].set_ylabel('Mean reward')
    fig.suptitle('Training samples vs greedy validation — mean ± five-seed SD',fontsize=13);finish(fig,figdir,FIGURES[1],s.MODES);sources.append([dest/'curve_summary.csv'])
    for metric,name in [('reward',FIGURES[2]),('route_accuracy',FIGURES[3])]:
        fig,ax=plt.subplots(2,2,figsize=(12,8))
        for i,cp in enumerate(CP):
            for j,obs in enumerate(s.OBS):rates_line(ax[i,j],rate,obs,cp,metric,'rate',[0.,.1,.3,.5],'all');ax[i,j].set_title(f'{OBS_TITLE[obs]} · {"validation-selected" if cp=="selected" else "fixed-terminal diagnostic"}')
        fig.suptitle(('Composite reward' if metric=='reward' else 'Route accuracy')+' by outage rate, all positions',fontsize=13);finish(fig,figdir,name,s.METHODS);sources.append([dest/'rate_summary.csv'])
    fig,ax=plt.subplots(2,2,figsize=(12,7.2));modes=('A0',*s.MODES);xx=np.arange(4)
    for j,obs in enumerate(s.OBS):
        for i,(metric,label) in enumerate([('budget_only_gain','Independent budget reward gain'),('theory_gap_expected','Expected reward gap to theory')]):
            for k,cp in enumerate(CP):
                vals=[lookup(overall,checkpoint='selected' if m=='A0' else cp,observation=obs,method=m,subset='missing') for m in modes];ax[i,j].bar(xx+(k-.5)*.32,[r[metric+'_mean'] for r in vals],.3,yerr=[r[metric+'_sd'] or 0 for r in vals],color='#7795b7' if k==0 else '#d387a3',capsize=3,label=cp)
            ax[i,j].axhline(0,color='#333',lw=.8);ax[i,j].set_xticks(xx,[LABEL[m] for m in modes]);ax[i,j].set_ylabel(label)
            if i==0:ax[i,j].set_title(OBS_TITLE[obs]);ax[i,j].legend(fontsize=8)
    fig.suptitle('Same-route continuous counterfactual and theoretical gap, missing positions',fontsize=12);finish(fig,figdir,FIGURES[4]);sources.append([dest/'nonzero_summary.csv'])
    fig,ax=plt.subplots(2,2,figsize=(12,7.5))
    for j,obs in enumerate(s.OBS):
        for i,metric in enumerate(('reward','route_accuracy')):
            rates_line(ax[i,j],burst,obs,'terminal',metric,'block',[1,2,4,8],'missing');ax[i,j].set_title(OBS_TITLE[obs]+' · terminal diagnostic' if i==0 else OBS_TITLE[obs])
    fig.suptitle('Missing positions in separated bursts — same terminal weights, A0 and controls',fontsize=13);finish(fig,figdir,FIGURES[5],('A0','zero','markov',*s.MODES));sources.append([dest/'burst_summary.csv'])
    fig,ax=plt.subplots(2,2,figsize=(12,7.5),sharex='col')
    for j,obs in enumerate(s.OBS):
        for m in modes:
            g=[lookup(seeds,checkpoint='selected' if m=='A0' else 'terminal',seed=seed,observation=obs,method=m,subset='all') for seed in SEEDS];ax[0,j].plot(SEEDS,[r['reward'] for r in g],marker='o',lw=1.8,color=COLOR[m],ls='--' if m=='A0' else '-')
        ax[0,j].set_title(OBS_TITLE[obs]);ax[0,j].set_ylabel('All-step reward')
        for k,m in enumerate(('B','C')):
            g=[lookup(pairs,checkpoint='terminal',seed=seed,observation=obs,method=m,reference='A',subset='all') for seed in SEEDS];ax[1,j].bar(np.array(SEEDS)+(k-.5)*.35,[r['delta_reward'] for r in g],.32,color=COLOR[m],label=f'{m}−A')
        ax[1,j].axhline(0,color='#333',lw=.8);ax[1,j].set_xticks(SEEDS);ax[1,j].set_xlabel('Paired seed');ax[1,j].set_ylabel('Terminal paired gain');ax[1,j].legend(fontsize=8)
    fig.suptitle('Five-seed stability · A0 vs fixed terminals, all nonzero scenarios',fontsize=13);finish(fig,figdir,FIGURES[6],modes);sources.append([dest/'seed_summary.csv',dest/'paired_by_seed.csv'])
    fig,ax=plt.subplots(2,2,figsize=(12,7.1))
    for j,obs in enumerate(s.OBS):
        for i,metric in enumerate(('reward','route_accuracy')):
            mult=100 if metric=='route_accuracy' else 1
            for k,cp in enumerate(CP):
                vals=[lookup(retention,checkpoint='selected' if m=='A0' else cp,bank='V2',observation=obs,method=m,subset='all') for m in modes];ax[i,j].bar(xx+(k-.5)*.32,[r[metric+'_mean']*mult for r in vals],.3,yerr=[(r[metric+'_sd'] or 0)*mult for r in vals],color='#7795b7' if k==0 else '#d387a3',capsize=3,label=cp)
            ax[i,j].set_xticks(xx,[LABEL[m] for m in modes]);ax[i,j].set_ylabel('Reward' if i==0 else 'Correct route (%)');
            if i==0:ax[i,j].set_title(OBS_TITLE[obs]+' training');ax[i,j].legend(fontsize=8)
            else:ax[i,j].set_ylim(0,105)
    fig.suptitle('Complete-observation retention on new test (0% dropout); old V7 separately archived',fontsize=13);finish(fig,figdir,FIGURES[7]);sources.append([dest/'retention_summary.csv'])
    write_json(dest/'figures_manifest.json',{name:{'sources':{str(p):digest(p) for p in source},'files':{str(figdir/f'{name}.{ex}'):digest(figdir/f'{name}.{ex}') for ex in ('png','pdf')}} for name,source in zip(FIGURES,sources,strict=True)})


def run(folder):
    dest=s.new_stage(folder,4);raw=source(folder);nonzero=expanded([r for r in raw if r['rate']>0]);allraw=expanded(raw);burst=expanded([r for r in raw if r['mode']=='burst']);ret_rows=retention_rows(folder,raw)
    groups={'condition_summary.csv':(allraw,(*KEY,'scenario','mode','rate','block')),'rate_summary.csv':(allraw,(*KEY,'rate')),'burst_summary.csv':(burst,(*KEY,'block')),'nonzero_summary.csv':(nonzero,KEY),'retention_summary.csv':(ret_rows,('checkpoint','bank','observation','method','subset'))}
    tables={name:summarize(rs,keys) for name,(rs,keys) in groups.items()};seed=prior.within_seed(nonzero,KEY);pair=pair_rows(seed);paired=pair_summary(pair);st,cur,modules=training_tables(folder);stsum=stability_summary(st);csum=curve_summary(cur);msum=module_summary(modules)
    tables.update({'seed_summary.csv':seed,'paired_by_seed.csv':pair,'paired_summary.csv':paired,'stability_by_seed.csv':st,'stability_summary.csv':stsum,'curve_by_seed.csv':cur,'curve_summary.csv':csum,'module_audit.csv':modules,'module_summary.csv':msum})
    for name,rows in tables.items():write_csv(dest/name,rows)
    write_json(dest/'summary.json',summary_json(folder,tables['nonzero_summary.csv'],paired,stsum,tables['retention_summary.csv'],msum))
    plot_all(folder,dest,tables['rate_summary.csv'],tables['burst_summary.csv'],tables['nonzero_summary.csv'],seed,pair,stsum,csum,msum,tables['retention_summary.csv']);print('Stage4 summaries and eight PNG/PDF figures complete.',flush=True)


def numeric(v):return None if v=='' or v is None else float(v)
def check_value(got,want):
    if want is None:require(got in ('',None),'Undefined statistic differs')
    else:np.testing.assert_allclose(float(got),want,rtol=0,atol=1e-12)


def verify_outputs(folder):
    dest=folder/'stage4';p=folder/'stage3'/'terminal_diagnostic';proof=read_json(p/'terminal_verification.json');require(proof['verdict']=='PASS' and proof['training_steps_added']==0,'Terminal diagnostic not independently verified')
    for name,h in proof['subjects'].items():require(digest(Path(name))==h,'Terminal evidence changed')
    require(digest(Path('scripts/chapter4/terminal_checkpoint_diagnostic_v2.py'))==proof['code_sha256'],'Terminal verification code changed')
    raw=source(folder);nonzero=expanded([r for r in raw if r['rate']>0]);allraw=expanded(raw);burst=expanded([r for r in raw if r['mode']=='burst']);ret=retention_rows(folder,raw)
    specs={'condition_summary.csv':(allraw,(*KEY,'scenario','mode','rate','block')),'rate_summary.csv':(allraw,(*KEY,'rate')),'burst_summary.csv':(burst,(*KEY,'block')),'nonzero_summary.csv':(nonzero,KEY),'retention_summary.csv':(ret,('checkpoint','bank','observation','method','subset'))};count=0
    for name,(rs,keys) in specs.items():
        actual=[typed(r) for r in read(dest/name)];g=group(rs,keys);require(len(actual)==len(g),'Aggregation groups omitted');seen=set()
        for row in actual:
            key=tuple(row[k] for k in keys);require(key not in seen,'Duplicate aggregate');seen.add(key);src=g[key];sp={seed:[r for r in src if r['seed']==seed] for seed in SEEDS};require(all(sp.values()) and row['seeds']==5 and all(len(v)==row['cases'] for v in sp.values()),'Seed/cases missing')
            for m in METRICS:
                vv=[]
                for rr in sp.values():
                    values=[x[m] for x in rr if x[m] is not None]
                    if values:vv.append(sum(values)/len(values))
                require(row[m+'_n_seeds']==len(vv),'Undefined metric seed count differs')
                for key2,value in [('mean',np.mean(vv) if vv else None),('sd',np.std(vv,ddof=1) if len(vv)>1 else None),('min',min(vv) if vv else None),('max',max(vv) if vv else None)]:check_value(row[m+'_'+key2],value)
            reward_by_seed={seed:np.mean([r['reward'] for r in v]) for seed,v in sp.items()};require(row['worst_reward_seed']==min(reward_by_seed,key=reward_by_seed.get),'Worst seed changed');count+=1
    seedrows=[typed(r) for r in read(dest/'seed_summary.csv')];smap={(r['checkpoint'],r['seed'],r['observation'],r['method'],r['subset']):r for r in seedrows};groups=group(nonzero,('checkpoint','seed','observation','method','subset'));require(len(smap)==len(groups),'Seed summary incomplete')
    for key,g in groups.items():
        r=smap[key]
        for m in METRICS:check_value(r[m],avg([x[m] for x in g]))
    pairs=[typed(r) for r in read(dest/'paired_by_seed.csv')];require(len(pairs)==2*3*7*6*5,'Paired coverage wrong')
    for r in pairs:
        x=smap[r['checkpoint'],r['seed'],r['observation'],r['method'],r['subset']];y=smap['selected' if r['reference']=='A0' else r['checkpoint'],r['seed'],r['observation'],r['reference'],r['subset']]
        for m in METRICS:check_value(r['delta_'+m],x[m]-y[m] if x[m] is not None and y[m] is not None else None)
        check_value(r['delta_reward'],r['delta_fixed_reward']+r['delta_budget_only_gain'])
    pg=group(pairs,('checkpoint','observation','subset','method','reference'));ps=[typed(r) for r in read(dest/'paired_summary.csv')];require(len(ps)==len(pg),'Paired summary missing')
    for r in ps:
        g=pg[r['checkpoint'],r['observation'],r['subset'],r['method'],r['reference']]
        for m in METRICS:
            key='delta_'+m;vs=[x[key] for x in g if x[key] is not None];require(r[key+'_n_seeds']==len(vs) and r[key+'_positive_seeds']==sum(v>0 for v in vs),'Pair sign/count wrong')
            check_value(r[key+'_mean'],np.mean(vs) if vs else None);check_value(r[key+'_sd'],np.std(vs,ddof=1) if len(vs)>1 else None);check_value(r[key+'_min'],min(vs) if vs else None);check_value(r[key+'_max'],max(vs) if vs else None)
    st=read(dest/'stability_by_seed.csv');require(len(st)==30,'Stability rows absent');rec=read_json(folder/'stage2'/'fit_receipts.json');rmap={(x['seed'],x['observation'],x['mode']):x for x in rec}
    def ddseq(v):return max((max(v[:i+1])-v[i] for i in range(len(v))),default=0)
    for row in st:
        key=int(row['seed']),row['observation'],row['method'];rr=rmap[key];d=s.fit_dir(folder/'stage2',*key);v=read(d/'validation.csv');t=read(d/'training.csv');a=[float(x['nonzero_reward']) for x in v];b=[float(x['sampled_reward']) for x in t];w=[sum(b[i:i+25])/25 for i in range(0,400,25)]
        want={'selected_update':rr['selected_update'],'validation_initial':a[0],'validation_final':a[-1],'validation_best':max(a),'validation_peak_to_final_drop':max(a)-a[-1],'validation_drawdown':ddseq(a),'validation_mid_drawdown':ddseq(a[:5]),'validation_late_drawdown':ddseq(a[4:]),'sampled_training_reward':sum(b)/len(b),'sampled_last100_reward':sum(b[-100:])/100,'sampled_mid_drawdown':ddseq(w[:8]),'sampled_late_drawdown':ddseq(w[8:]),'first95_update':next(int(v[i]['update']) for i,x in enumerate(a) if x>=a[0]+.95*(max(a)-a[0])-1e-15)}
        for k,value in want.items():check_value(row[k],value)
    audit=read(dest/'module_audit.csv');require(len(audit)==210,'Missing module audit')
    for row in audit:
        rr=rmap[int(row['seed']),row['observation'],row['method']];z=rr['groups'][row['module']];require(row['initial_parameter_sha256']==z['initial']['parameters'] and row['final_parameter_sha256']==z['final']['parameters'] and row['selected_parameter_sha256']==z['selected']['parameters'] and row['buffers_unchanged']=='True','Module hash drift')
        for k in ('nonzero_gradient_steps','max_gradient_norm','mean_gradient_norm','actual_final_delta_l2','actual_selected_delta_l2'):check_value(row[k],z[k])
    # Rebuild each plotted training curve point from the logged sample / validation values.
    curves=read(dest/'curve_by_seed.csv')
    require(len(curves)==30*(16+9),'Wrong curve count')
    for row in curves:
        d=s.fit_dir(folder/'stage2',int(row['seed']),row['observation'],row['method']);i=int(row['update'])
        if row['kind']=='sampled_training':value=np.mean([float(x['sampled_reward']) for x in read(d/'training.csv')[i-25:i]])
        else:value=float(next(x['nonzero_reward'] for x in read(d/'validation.csv') if int(x['update'])==i))
        check_value(row['reward'],value)
    # Cross-seed plot summaries must reduce the independently checked per-fit curves.
    cgroup=group([r|{'update':int(r['update']),'reward':float(r['reward'])} for r in curves],('observation','method','kind','update'))
    crows=read(dest/'curve_summary.csv');require(len(crows)==len(cgroup),'Missing curve aggregate')
    for r in crows:
        vv=[x['reward'] for x in cgroup[r['observation'],r['method'],r['kind'],int(r['update'])]];require(len(vv)==5 and int(r['reward_n_seeds'])==5,'Curve seed count wrong')
        for k,v in [('mean',np.mean(vv)),('sd',np.std(vv,ddof=1)),('min',min(vv)),('max',max(vv))]:check_value(r['reward_'+k],v)
    sr=read(dest/'stability_summary.csv');require(len(sr)==9,'Missing stability aggregate')
    for r in sr:
        for metric in STABILITY:
            vv=[]
            for seed0 in SEEDS:
                source_rows=[x for x in st if int(x['seed'])==seed0 and x['method']==r['method'] and (r['observation']=='combined' or x['observation']==r['observation'])]
                require(len(source_rows)==(2 if r['observation']=='combined' else 1),'Missing stability seed')
                vv.append(np.mean([float(x[metric]) for x in source_rows]))
            require(int(r[metric+'_n_seeds'])==5,'Stability seed count wrong')
            for k,v in [('mean',np.mean(vv)),('sd',np.std(vv,ddof=1)),('min',min(vv)),('max',max(vv))]:check_value(r[metric+'_'+k],v)
    mr=read(dest/'module_summary.csv');require(len(mr)==21,'Missing module summary')
    for r in mr:
        items=[x for x in audit if x['method']==r['method'] and x['module']==r['module']];require(len(items)==10,'Missing fit module')
        wanted={'fits':10,'allowed_fits':sum(x['allowed']=='True' for x in items),'nonzero_gradient_fits':sum(int(x['nonzero_gradient_steps'])>0 for x in items),'changed_final_fits':sum(float(x['actual_final_delta_l2'])>0 for x in items),'changed_selected_fits':sum(float(x['actual_selected_delta_l2'])>0 for x in items),'buffers_unchanged_fits':sum(x['buffers_unchanged']=='True' for x in items),'max_final_delta_l2':max(float(x['actual_final_delta_l2']) for x in items)}
        for k,v in wanted.items():check_value(r[k],v)
    fm=read_json(dest/'figures_manifest.json');require(tuple(fm)==FIGURES,'Figure list differs')
    for name,m in fm.items():
        for path,h in (m['sources']|m['files']).items():require(digest(Path(path))==h,'Figure source/file changed')
        with Image.open(dest/'figures'/f'{name}.png') as im:require(im.width>1000 and im.height>500,'Invalid plot size');im.verify()
        require((dest/'figures'/f'{name}.pdf').read_bytes().startswith(b'%PDF-'),'Invalid PDF')
    summary=read_json(dest/'summary.json');require(summary['selected_at_zero']==sum(x['selected_update']==0 for x in rec) and summary['fits']==30,'Summary selection counts differ')
    ns=[typed(r) for r in read(dest/'nonzero_summary.csv')]
    for cp,obsrows in summary['summary'].items():
        for obs,subs in obsrows.items():
            for sub,methods in subs.items():
                for m,vals in methods.items():
                    item=lookup(ns,checkpoint=cp,observation=obs,method=m,subset=sub)
                    for key,val in vals.items():check_value(val,item[key])
    return [f'{count} aggregate rows independently recomputed; all five seeds','all paired decomposition and wins; primary and terminal separated','30 stability and 210 module rows, authentic sampled/validation curves checked','terminal diagnostic bound to same test/weights with zero training added','eight PNG and PDF figures verified with source hashes']


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run(a.run)
if __name__=='__main__':main()
