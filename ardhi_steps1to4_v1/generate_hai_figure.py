"""Regenerate HAI figure from supplied saved CSVs; no scoring or fitting."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
C=ROOT/'evidence/comparison'
clean=pd.read_csv(C/'clean_summary.csv');probe=pd.read_csv(C/'probe_summary.csv')
rules=['archived_global','matched_global','channel_calibrated']
names=['Archived\nglobal','Matched\nglobal','Channel-\ncalibrated']
colors=['#eeeeee','#9f9f9f','#315b6d'];hatches=['','///','']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'pdf.fonttype':42,
                     'axes.spines.top':False,'axes.spines.right':False})
fig,(ax,bx)=plt.subplots(1,2,figsize=(10.5,4.1),gridspec_kw={'width_ratios':[.85,1.6]})
values=[100*clean.loc[clean.rule.eq(r),'alarm_fraction'].iloc[0] for r in rules]
bars=ax.bar(np.arange(3),values,width=.62,color=colors,edgecolor='black',linewidth=.7)
for bar,h,v in zip(bars,hatches,values):
 bar.set_hatch(h);ax.text(bar.get_x()+bar.get_width()/2,v+.045,f'{v:.3f}%',ha='center',va='bottom',fontsize=11.5)
allowed=values[1]+.5
ax.axhline(2,color='black',ls='--',lw=1)
ax.text(-.4,2.04,'Absolute limit: 2%',fontsize=11,va='bottom')
ax.axhline(allowed,color='#8b3c31',ls=':',lw=1.4)
ax.text(-.4,allowed+.04,f'Matched + 0.5 pp: {allowed:.3f}%',ha='left',va='bottom',fontsize=10.5,color='#8b3c31')
ax.set_xticks(range(3),names);ax.tick_params(axis='x',labelsize=11.5)
ax.set_ylabel('Clean alarm fraction (%)');ax.set_ylim(0,2.4)
ax.set_title('(a) Clean alarm cost',loc='left',fontsize=13,fontweight='bold')
ax.set_axisbelow(True);ax.yaxis.grid(True,alpha=.18)
labels=[];conditions=[]
for group,short in [('single_P1_FT01','P1_FT01'),('single_P3_FIT01','P3_FIT01'),('six_channels','Six-ch.')]:
 for sign in [-1,1]:labels.append(short+'\n'+('negative' if sign<0 else 'positive'));conditions.append((group,sign))
x=np.arange(6);width=.25
for j,rule in enumerate(rules):
 y=[]
 for group,sign in conditions:
  subset=probe[probe.rule.eq(rule)&probe.group.eq(group)&probe.sign.eq(sign)]
  assert len(subset)==3
  y.append(float(subset.additional_alarm_fraction.mean()*100))
 bx.bar(x+(j-1)*width,y,width=width,color=colors[j],edgecolor='black',linewidth=.6,
        hatch=hatches[j],label=names[j].replace('-\n','-').replace('\n',' '))
 for k,v in enumerate(y):
  if j==2:bx.text(x[k]+width,v+1.8,f'{v:.1f}',ha='center',va='bottom',fontsize=11)
bx.axhline(80,color='black',ls='--',lw=1)
bx.text(3.55,81.8,'80% criterion',ha='right',fontsize=11)
bx.set_xticks(x,labels);bx.tick_params(axis='x',labelsize=11)
bx.set_ylabel('Mean additional-alarm fraction (%)');bx.set_ylim(0,124)
bx.set_yticks([0,20,40,60,80,100])
bx.set_title('(b) Fixed synthetic-probe response',loc='left',fontsize=13,fontweight='bold')
bx.set_axisbelow(True);bx.yaxis.grid(True,alpha=.18)
bx.legend(loc='upper left',bbox_to_anchor=(-.02,1.01),ncol=3,frameon=False,fontsize=10.5,columnspacing=.8,handlelength=1.3)
fig.subplots_adjust(left=.065,right=.985,bottom=.18,top=.88,wspace=.32)
fig.savefig(ROOT/'HAI_Calibration_Comparison.pdf')
fig.savefig(ROOT/'HAI_Calibration_Comparison.png',dpi=220)
