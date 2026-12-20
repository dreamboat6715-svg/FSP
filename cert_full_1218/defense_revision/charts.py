from pathlib import Path
import os
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
os.chdir(Path(__file__).resolve().parent)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np,pandas as pd
figs=Path("figures");figs.mkdir(exist_ok=True)
for file in ['msyh.ttc','msyhbd.ttc']:
    p=Path('C:/Windows/Fonts')/file
    if p.exists():font_manager.fontManager.addfont(p)
navy='#142F47';muted='#486278';teal='#007767';orange='#B34925';violet='#5954AE';pale='#E4ECF1'
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans'],
   'font.size':10,'axes.unicode_minus':False,'text.color':navy,'axes.labelcolor':navy,'xtick.color':muted,'ytick.color':muted,
   'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'pdf.fonttype':42})
def export(f,name):
    for ext in ('png','pdf'): f.savefig(figs/(name+'.'+ext),dpi=155,facecolor='white')
    plt.close(f)
def title(f,s,small):
    f.text(.045,.92,s,fontsize=19,weight='bold')
    f.text(.046,.86,small,fontsize=11,color=muted)
def trade():
    dat=pd.read_csv('frontier.csv'); dat=dat[dat.objective.str.startswith('limit_')].copy()
    dat['cap']=dat.objective.str.split('_').str[1].astype(float)
    dat=dat[dat.cap<=.20]
    f,axes=plt.subplots(1,2,figsize=(12.6,5.25))
    f.subplots_adjust(left=.073,right=.965,bottom=.22,top=.72,wspace=.235)
    title(f,'减少误切换的代价','两批独立样本，每批 6 个共同场景 × 30,000 回合。固定误切换上限后，求使平均损失最低的可行防御策略。')
    for i,(ax,col,scale,label) in enumerate(zip(axes,['loss','brake'],[1,100],['最低平均损失（任务·秒）','同一策略下的制动概率（%）'])):
        for name,part,color,style in [('样本内求解',dat.fit==dat.test,teal,'-'),('跨样本复验',dat.fit!=dat.test,orange,'--')]:
            z=dat[part].groupby('cap')[col].mean()*scale
            ax.plot(z.index,z.values,style,color=color,linewidth=2.4 if style=='-' else 1.4,label=name)
            ax.scatter(z.index,z.values,facecolor=color if style=='-' else 'white',edgecolor=color,s=22 if style=='-' else 12,zorder=3)
        ax.grid(axis='y',color=pale);ax.set_axisbelow(True)
        ax.set_title(label,loc='left',pad=12,fontsize=12,weight='bold')
        ax.set_xticks([0,.05,.10,.15,.20]);ax.set_xlabel('允许的误切换次数上限（次/回合）',labelpad=9)
        ax.set_ylim((17.4,24.7) if i==0 else (85.4,97.4))
        ax.legend(frameon=False,loc='upper right' if i==0 else 'lower right',ncol=1)
    f.text(.045,.055,'每个样本完整计算 17 种可行防御动作组合。曲线按同一误切换上限取两批均值，仅描述这组六场景及其观测编码。',color=muted)
    export(f,'frontier')
def comparison():
    m=pd.read_csv("tables/main.csv").set_index('method')
    a=pd.read_csv("tables/common_six.csv").set_index('method')
    f,axes=plt.subplots(1,3,figsize=(13.5,7.4),gridspec_kw={'width_ratios':[1.32,1,1]})
    f.subplots_adjust(left=.181,right=.982,bottom=.166,top=.77,wspace=.16)
    title(f,'FSP 部署策略与原始对照','20 个新种子  /  每种子 800 万训练回合  /  误切换、制动在相同的六个场景中等权计算')
    names=['B0_NoInspect','B1_Random','B2_AgeGreedy','B3_VoIRule','B4_NominalBR','B5_MixBR','B6_FSP_Q','B7_OS_MCCFR','Cert_FSP','FSP_Mode','FSP_Local','FSP_Quiet','FSP_Project','Rule_Prior','FSP_Mixed','FSP_Reserve','FSP_Care']
    labels=['B0  不核验','B1  随机','B2  年龄贪心','B3  信息价值','B4  标称响应','B5  混合响应','B6  FSP-Q','B7  OS-MCCFR','原版 Cert-FSP','众数版','局部版','静默版','投影版','纯规则对照','混合版','保留版','低误切换版']
    for k,(ax,col,lab) in enumerate(zip(axes,['W_est','false_sw','brake'],['最坏损失（任务·秒）','误切换（次/回合）','制动概率（%）'])):
        ax.set_ylim(len(names)-.4,-.6)
        ax.set_yticks(range(len(names)),labels if k==0 else ['']*len(names))
        ax.tick_params(axis='both',length=0,pad=6)
        if k==0:ax.set_xlim(31,45);ax.set_xticks([32,35,38,41])
        if k==1:ax.set_xlim(-.01,max(.25,a.false_sw.max()*1.37));ax.set_xticks([0,.1,.2,.3] if a.false_sw.max()>=.3 else [0,.1,.2])
        if k==2:ax.set_xlim(84,104);ax.set_xticks([85,90,95,100])
        ax.set_title(lab,loc='left',fontsize=11.4,pad=13,weight='bold')
        ax.grid(axis='x',color=pale);ax.set_axisbelow(True)
        for i,name in enumerate(names):
            colr=orange if name=='Cert_FSP' else (teal if name in ('FSP_Project','FSP_Care') else (violet if name in ('B7_OS_MCCFR','Rule_Prior') else muted))
            if i in (8,12,16):ax.axhspan(i-.46,i+.46,color=colr,alpha=.068,linewidth=0)
            if k==0:ax.get_yticklabels()[i].set_color(colr)
            if k==0 and name not in m.index:
                ax.text(33,i,'另组复验',color=muted,fontsize=9,va='center')
                continue
            v=m.at[name,col] if k==0 else a.at[name,col]*(100 if k==2 else 1)
            if k==0:
                x1=m.at[name,'W_lo'];x2=m.at[name,'W_hi'];pt=x2+.23
            else:
                x1=0 if k==1 else 84;x2=v;pt=v+(.015 if k==1 else .5)
            ax.plot([x1,x2],[i,i],c=colr,alpha=.54 if k==0 else .27,lw=2.2,solid_capstyle='round')
            ax.plot(v,i,marker='o',ms=5.6,c=colr)
            ax.text(pt,i,format(v,['.3f','.4f','.2f'][k]),va='center',fontsize=9,color=colr)
    f.text(.045,.073,'左图线段表示各种子损失上下界的均值，圆点为最坏损失点估计的均值。右两图均使用同一批固定场景。',color=muted)
    f.text(.045,.035,'后三项仅在补充组复验最坏损失。投影版与纯规则对照分列，用于检查学习策略对结果的贡献。',color=muted)
    export(f,'comparison')
if __name__=='__main__':
    trade()
    if Path('tables/main.csv').exists():comparison()
