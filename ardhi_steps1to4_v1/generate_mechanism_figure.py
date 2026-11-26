"""Regenerate the manuscript figure from the supplied derived evidence tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
P=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
r=pd.read_csv(P/'evidence/response_summary.csv');d=pd.read_csv(P/'evidence/dpit301_probe_residuals.csv')
c=pd.read_csv(P/'evidence/channel_contributors.csv');tau=r[(r.snapshot=='clean_refit')&(r.intervention=='original')&(r.context=='later_probe')].threshold.iloc[0]
fig=plt.figure(figsize=(7.2,5.3),layout='constrained');gs=GridSpec(2,2,figure=fig,height_ratios=[1,1.25],width_ratios=[1.25,1])
a=fig.add_subplot(gs[0,:]);t=(d.end-d.end.iloc[0])/60
for field,label,color in [('clean','Clean refit','#24547a'),('poison','Poisoned refit','#a52b32')]:a.plot(t,d[field],lw=1,color=color,label=label)
a.axhline(np.expm1(tau),color='.25',ls='--',lw=1,label='Shared alarm threshold')
a.set(xlabel='Minutes since first eligible probe endpoint',ylabel='DPIT301 normalized residual',title='(a) Same probe inputs, different predictor responses');a.set_ylim(3,33);a.legend(ncol=3,loc='upper right',frameon=False,fontsize=7)
b=fig.add_subplot(gs[1,0]);states=[('clean_refit','original'),('poison25_refit','original'),('poison25_refit','threshold_initial'),('poison25_refit','restore_target_clean'),('poison25_refit','restore_affected_clean')]
labels=['Clean refit','Poisoned refit','Initial threshold','Restore FIT301','Restore affected set'];vals=[]
for snap,state in states:
 x=pd.read_csv(P/'evidence/paired_attribution.csv');row=x[(x.snapshot==snap)&(x.intervention==state)&(x.baseline=='clean_refit')].iloc[0];vals.append(int(row.poisoned_additional_windows))
y=np.arange(len(vals));b.barh(y,vals,color=['#24547a','#a52b32','#8d8d8d','#8d8d8d','#507653'],height=.62)
b.set_yticks(y,labels);b.invert_yaxis();b.set(xlim=(0,390),xlabel='Paired additional alarms /354 windows',title='(b) Offline interventions')
for yi,v in zip(y,vals):b.text(v+5,yi,str(v),va='center',fontsize=8)
e=fig.add_subplot(gs[1,1]);sources=['clean_refit','poison25_refit'];yy=np.arange(2);left=np.zeros(2)
for channel,color in [('AIT201','#6c8eae'),('FIT503','#c5a46a')]:
 counts=[int(round(c[(c.snapshot==s)&(c.context=='numerical_reference')&(c.channel==channel)].maximum_fraction_ties_included.iloc[0]*24)) for s in sources]
 e.barh(yy,counts,left=left,label=channel,color=color,height=.45)
 for yi,v,st in zip(yy,counts,left):e.text(st+v/2,yi,str(v),ha='center',va='center')
 left+=counts
e.set_yticks(yy,['Clean refit','Poisoned refit']);e.invert_yaxis();e.set(xlim=(0,24),xticks=[0,12,24],xlabel='Controls with channel as maximum /24',title='(c) Reference-control contributors');e.legend(loc='center',bbox_to_anchor=(.5,.5),frameon=False,ncol=2,fontsize=7)
fig.savefig(P/'SWaT_Response_Mechanism.pdf',bbox_inches='tight');fig.savefig(P/'SWaT_Response_Mechanism.png',dpi=200,bbox_inches='tight')
