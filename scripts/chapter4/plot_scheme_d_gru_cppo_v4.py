"""Six paper figures built exclusively from the paired seed table."""
from scripts.chapter4.analyze_scheme_d_gru_cppo_v4 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
font='/System/Library/Fonts/STHeiti Light.ttc'
if Path(font).exists():
    font_manager.fontManager.addfont(font)
    plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b8c2ce','axes.titleweight':'bold','font.size':10})
names=dict(zip(PRIMARY,['完整观测','零填充','上一帧','普通 GRU','V1 任务','V3-A','V3-C','V3-D','解析预测']))
colors=dict(zip(PRIMARY,['#586474','#ad4222','#987015','#8557af','#006e67','#536dd4','#b84087','#0076ac','#384c34']))
raw=defaultdict(list)
for r in rows(OUT/'seed.csv'):raw[r['obs'],r['scope'],r['subset'],r['method']].append(r)
def series(o,m,metric='reward',scope='nonzero',sub='all'):
    a=raw[o,scope,sub,m];assert len(a)==5
    return np.array([float(t[metric]) if t[metric] else np.nan for t in a])
figdir=OUT/'figures';figdir.mkdir(exist_ok=True)
def canvas(title,n=1,shared=True):
    fig,axs=plt.subplots(n,2,squeeze=False,figsize=(12,4.6 if n==1 else 7.4),sharey='row' if shared else False)
    fig.subplots_adjust(left=.085,bottom=.19 if n==1 else .125,right=.975,top=.79 if n==1 else .86,hspace=.48,wspace=.23)
    fig.suptitle(title,x=.05,y=.97,ha='left',fontsize=16,weight='bold',color='#193554')
    for line in axs:
        for ax,text in zip(line,['部分缺测','整帧缺测']):
            ax.set_title(text,loc='left');ax.set_axisbelow(True);ax.grid(axis='y',alpha=.23)
    return fig,axs
def save(fig,name,note):
    fig.text(.05,.024,note,fontsize=9,color='#40566d')
    for ext in ['png','pdf']:fig.savefig(figdir/(name+'.'+ext),dpi=180)
    plt.close(fig)
def curves(name,title,metric,burst=False):
    fig,axs=canvas(title,2)
    xs=[1,2,4,8] if burst else [0,10,30,50]
    scopes=['length'+str(i) for i in xs] if burst else ['complete_00_0','rate10','rate30','rate50']
    for j,methods in enumerate([('full','zero','locf','gru','V1','markov'),('zero','V1','A','C','D')]):
        for ax,o in zip(axs[j],OBS):
            for i,m in enumerate(methods):
                y=np.stack([series(o,m,metric,k) for k in scopes])
                pos=np.array(xs)+(i-(len(methods)-1)/2)*(.047 if burst else .45)
                ax.errorbar(pos,y.mean(1),yerr=y.std(1,ddof=1),capsize=2,elinewidth=.8,lw=1.6,marker='osD^vP'[i],markersize=4,color=colors[m],label=names[m])
            ax.set_xticks(xs);ax.set_xlabel('连续缺测长度（步）' if burst else '缺测率（%）')
            if metric=='accuracy':ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.legend(ncol=3,fontsize=8,loc='best',framealpha=.85)
        axs[j,0].set_ylabel(('V7 对照组' if not j else '候选与基准')+' · '+('正确率' if metric=='accuracy' else '综合奖励'))
    save(fig,name,'全部位置，五种子均值 ± 样本标准差。横向微移以区分误差线。'+('每种长度等权平均三档非零缺测率。' if burst else '各非零缺测率等权平均随机与四种连续模式。'))
curves('01_reward','不同缺测率下的综合奖励','reward')
curves('02_accuracy','不同缺测率下的离散策略正确率','accuracy')
curves('03_burst','连续缺测长度与综合奖励','reward',True)
fig,axs=canvas('状态切换且缺测时的联合决策',2)
for j,k in enumerate(['reward','accuracy']):
    for ax,o in zip(axs[j],OBS):
        for i,m in enumerate(PRIMARY):
            z=series(o,m,k,sub='missing_switch')
            ax.bar(i,z.mean(),yerr=z.std(ddof=1),capsize=3,color=colors[m],width=.71)
        ax.axhline(0,color='#485664',lw=.7);ax.set_xticks(range(9),[names[m] for m in PRIMARY],rotation=26,ha='right')
        if j:ax.yaxis.set_major_formatter(PercentFormatter(1))
    axs[j,0].set_ylabel(['综合奖励','策略正确率'][j])
save(fig,'04_switch','仅统计状态切换且缺测的位置。15 个非零场景等权，柱为五种子均值，误差线为样本标准差。')
fig,axs=canvas('冻结同一模型后，提供历史带来的奖励变化',2)
for j,sub in enumerate(['all','missing']):
    for ax,o in zip(axs[j],OBS):
        ax.axhline(0,c='#657586',lw=.9)
        for i,m in enumerate(CAND):
            d=series(o,m,sub=sub)-series(o,m+'_empty',sub=sub)
            ax.scatter(i+np.linspace(-.12,.12,5),d,color=colors[m],s=21,alpha=.6)
            ax.errorbar(i,d.mean(),yerr=d.std(ddof=1),fmt='D',capsize=5,color=colors[m],mec='white')
        ax.set_xticks(range(4),[names[m] for m in CAND])
    axs[j,0].set_ylabel(['全位置奖励差','仅缺测位置奖励差'][j])
save(fig,'05_history','正常历史减空历史，15 个非零场景等权。圆点为种子，菱形与误差线为均值 ± 样本标准差。空历史触发原零输出分支。')
fig,axs=canvas('同模型奖励恢复比例与跨种子稳定性',2,False)
methods=('locf','gru','V1','A','C','D','markov')
for j,key in enumerate(['recovery','reward']):
    for ax,o in zip(axs[j],OBS):
        for i,m in enumerate(methods):
            a=series(o,m,key);z=a[np.isfinite(a)]
            if len(z):
                ax.scatter(i+np.linspace(-.12,.12,len(z)),z,color=colors[m],alpha=.55,s=15)
                ax.errorbar(i,z.mean(),yerr=z.std(ddof=1) if len(z)>1 else None,fmt='D',color=colors[m],capsize=3)
            if not j:ax.text(i,.95,str(len(z))+'/5',ha='center',va='top',transform=ax.get_xaxis_transform(),fontsize=9)
        ax.set_xticks(range(7),[names[m] for m in methods],rotation=22,ha='right')
        if not j:ax.margins(y=.25);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.axhline(0,c='#718096',lw=.7)
    axs[j,0].set_ylabel(['恢复比例（仅正分母）','全位置奖励'][j])
save(fig,'06_recovery','15 个非零场景等权。上排标注有效种子数，各面板独立纵轴。圆点为种子，菱形为均值，误差线为样本标准差；仅一个有效值时无误差线。')
write_json(OUT/'figure_sources.json',v.subjects(figdir)|{str(p):digest(p) for p in OUT.glob('*.csv')})
