"""Final common-budget replication figure, separately from the earlier operating-point study."""
from charts import *
from validation import names
def final_plot():
    t=pd.read_csv('final/overview.csv').set_index('method')
    groups=[
    ('Cert_FSP','原版 Cert-FSP'),('FSP_Balance','均衡版'),('FSP_Care','低误切换版'),('FSP_Efficient','低延误版'),
    ('FSP_Mixed','混合版'),('FSP_Screen','去重版'),('FSP_Project','投影版'),
    ('Rule_Fixed','固定概率规则'),('Rule_Prior','纯规则对照'),
    ('B0_NoInspect','B0  不核验'),('B1_Random','B1  随机'),('B2_AgeGreedy','B2  年龄贪心'),('B3_VoIRule','B3  信息价值'),
    ('B4_NominalBR','B4  标称响应'),('B5_MixBR','B5  混合响应'),('B6_FSP_Q','B6  FSP-Q'),('B7_OS_MCCFR','B7  OS-MCCFR')]
    assert set(t.index)==set(n for n,l in groups)==set(names)
    fig,axes=plt.subplots(1,4,figsize=(14.4,8.2),gridspec_kw={'width_ratios':[1.13,1,1,1]})
    fig.subplots_adjust(top=.78,left=.16,right=.975,wspace=.19,bottom=.15)
    title(fig,'四期仿真结果    /    同预算独立复验','17 种策略，20 个独立种子。原学习方法每种子训练 800 万回合，部署调整共用同一份 FSP 防御表。')
    for i,(ax,x,lab,ticks,lo,hi,dec) in enumerate(zip(axes,['W_est','loss','false_sw','brake'],
        ['最坏损失（任务·秒）','平均损失（任务·秒）','误切换（次/回合）','制动概率（%）'],
        [[32,35,38,41],[18,22,26,30],[0,.05,.10,.15,.20],[85,90,95,100]],
        [31.35,17.8,-.011,84],[46,36,.279,104],[5,3,4,2])):
        ax.set_ylim(16.65,-.65);ax.set_xlim(lo,hi);ax.set_xticks(ticks)
        ax.tick_params(axis='both',length=0,pad=6,labelsize=9.6)
        ax.set_yticks(range(len(groups)),[s for n,s in groups] if i==0 else ['']*len(groups))
        ax.set_title(lab,loc='left',fontsize=11,pad=13,weight='bold')
        ax.grid(axis='x',color=pale);ax.set_axisbelow(True)
        for j,(name,l) in enumerate(groups):
            color=teal if j in (1,2,3) else (orange if j==0 else (violet if j in (7,8) else muted))
            if j==0 or j==1:ax.axhspan(j-.47,j+.47,color=color,alpha=.08,linewidth=0)
            if j in (7,9):ax.axhline(j-.5,color=pale,lw=.8)
            if not i:ax.get_yticklabels()[j].set_color(color)
            y=t.at[name,x]*(100 if i==3 else 1)
            a,b=(t.at[name,'W_lo'],t.at[name,'W_hi']) if i==0 else (max(lo,0),y)
            best=abs(t.at[name,x]-t[x].min())<1e-10
            ax.plot([a,b],[j,j],lw=2.2,color=color,alpha=.48 if not i else .24,solid_capstyle='round')
            ax.plot(y,j,marker='D' if best else 'o',ms=5.1,color=color)
            ax.text(b+.034*(hi-lo),j,f'{y:.{dec}f}',va='center',color=color,fontsize=9,weight='bold' if best else 'normal')
    fig.text(.043,.075,'菱形为本列最低值，含并列。第一列线段连接各训练种子上下界的均值，点为最坏损失估计值的均值。',color=muted)
    fig.text(.043,.038,'其余三列使用相同的六个评估场景。最坏损失与共同场景指标分别统计，不能从多行挑选各列最低值作为同一策略的成绩。',color=muted)
    export(fig,'replication')
if __name__=='__main__':final_plot()
