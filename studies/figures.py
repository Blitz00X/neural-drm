"""Rebuild the three English figures using the archived measurements."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

base=Path(__file__).resolve().parent
ink='#162e42'
teal='#00776f'
amber='#ad5219'
gray='#506379'
bg='#f6f8fa'
plt.rcParams.update({'text.color':ink,'font.size':12,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'xtick.color':gray,'ytick.color':gray,'xtick.major.size':0,'ytick.major.size':0})
def read(path):
    with (base/path).open() as f:return list(csv.DictReader(f))
def frame(title,sub,height=4.7):
    f=plt.figure(figsize=(11,height),facecolor=bg)
    f.text(.045,.89,title,weight='bold',size=20)
    f.text(.045,.79,sub,color=gray,size=12)
    return f
def save(f,name):
    f.savefig(base.parent/'figures'/name,dpi=160)
    plt.close(f)

data=read('information/results/confirmation.csv')
f=frame('A passing score can hide missing information',
        'Maps passing both prediction tests, out of 512. Each column uses the same 512 terrains.',4.5)
ax=f.add_axes([.22,.22,.74,.45])
amps=[.01,.025,.05,.1,.2]
counts=np.array([[sum(int(r['passed']) for r in data if r['observed']==m and float(r['amp'])==a)
                 for a in amps] for m in ['A','aligned','AB']])
ax.imshow(counts,aspect='auto',vmin=0,vmax=512,cmap=LinearSegmentedColormap.from_list('counts',['#e6edef','#00675f']))
for (i,j),n in np.ndenumerate(counts):
    ax.text(j,i,str(n),va='center',ha='center',fontsize=17,weight='bold',color='white' if n>320 else ink)
ax.set_xticks(range(5),['1%','2.5%','5%','10%','20%'])
ax.set_yticks(range(3),['0 bits learned','8 bits learned','16 bits learned'])
ax.tick_params(pad=8)
for x in np.arange(.5,4):ax.axvline(x,color=bg,lw=3)
for y in [.5,1.5]:ax.axhline(y,color=bg,lw=3)
f.text(.045,.055,'Columns show peak relief as a share of the height range. Bits refer only to 16 hidden signs.',color=gray)
save(f,'information.png')

f=frame('Three paths with 100 points beat one path with 300',
        'Successful predictions on an unseen patch, out of 96 paired trials. Heights were rounded to 8 bits.')
ax=f.add_axes([.26,.18,.66,.53],facecolor=bg)
arms=['one100','one300','three100','three300']
for idx,(file,c,label) in enumerate([('coverage',ink,'Shared terrain'),('landscape',teal,'Different terrain per trial')]):
    rows=read('transfer/results/'+file+'_summary.csv')
    values=[next(int(r['success']) for r in rows if r['arm']==a and r['region']=='D') for a in arms]
    ys=np.arange(4)+.17*(2*idx-1)
    ax.barh(ys,values,height=.28,color=c,label=label)
    for y,v in zip(ys,values): ax.text(v+1,y,str(v),va='center',weight='bold',color=c)
ax.set_yticks(range(4),['One path · 100','One path · 300','Three paths · 100','Three paths · 300'])
ax.tick_params(pad=10)
ax.set_xticks([])
ax.invert_yaxis()
ax.set_xlim(0,102)
ax.legend(loc='upper left',bbox_to_anchor=(-.01,-.03),frameon=False,ncol=2)
save(f,'paths.png')

f=frame('Which observations fit together?',
        'Each sign in D depends on the matching cell in A and B. A shaded cell means its sign is known.',5.2)
for j,title in enumerate(['Patch A','Patch B','Inferred in D']):
    f.text(.39+.15*j,.695,title,ha='center',weight='bold')
for i,(title,known) in enumerate([('Separate halves',0),('Matching halves',8)]):
    y=.385-.29*i
    f.text(.045,y+.13,title,weight='bold',size=14)
    f.text(.045,y+.065,'16 observations',color=gray)
    a=np.arange(16).reshape(4,4)<8
    b=a if i else ~a
    for j,s in enumerate([a,b,a&b]):
        ax=f.add_axes([.33+.15*j,y,.12,.25])
        ax.pcolormesh(s[::-1],edgecolors=bg,linewidths=2,cmap=matplotlib.colors.ListedColormap(['#dce4eb',teal if j==2 else ink]),vmin=0,vmax=1)
        ax.set_axis_off()
    f.text(.79,y+.135,f'{known} bits',weight='bold',color=teal,size=17)
    f.text(.79,y+.075,f'{2**(16-known):,} possible',size=11)
    f.text(.79,y+.025,'sign patterns',size=11)
save(f,'overlap.png')
