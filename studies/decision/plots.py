"""Figures use the archived counts. No network or raw images needed."""
from verify import load,folder
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap

ink='#132f44'; teal='#00736b'; gold='#b44c22'; muted='#465d6e'; bg='#f7f9fa'
mpl.rcParams.update({'font.size':12,'text.color':ink,'axes.spines.top':False,
    'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,
    'xtick.color':muted,'ytick.color':muted,'xtick.major.size':0,'ytick.major.size':0})
def fig(head,sub,h):
    f=plt.figure(figsize=(11,h),facecolor=bg)
    f.text(.045,.90,head,fontsize=19,weight='bold')
    f.text(.045,.81,sub,color=muted)
    return f
def save(f,name):
    f.savefig(folder.parent/name,dpi=155)
    plt.close(f)
f=fig('One bit of information, two different decisions',
      'Each dot represents one of eight equally likely outcomes. The answer is a three-bit symbol.',5)
for row,(name,values,color) in enumerate([('A',[2,2,2,2,0],teal),('B',[4,1,1,1,1],gold)]):
    y=.50-.27*row
    f.text(.05,y+.015,name,color=color,weight='bold',fontsize=24)
    for i,count in enumerate(values):
        ax=f.add_axes([.13+.098*i,y-.015,.085,.125])
        ax.set_xlim(-.5,1.5);ax.set_ylim(-.5,1.5);ax.axis('off')
        for j in range(count):ax.scatter(j%2,1-j//2,s=159,color=color)
        if not row:f.text(.172+.098*i,.695,['000','001','010','100','111'][i],ha='center',weight='bold')
    rec=next(r for r in load('states') if r['law']==name)
    for x,key,title in [(.72,'top1','One guess'),(.89,'top4','Four guesses')]:
        f.text(x,y+.015,f"{100*float(rec[key]):g}%",ha='center',fontsize=21,color=color,weight='bold')
        if not row:f.text(x,.695,title,ha='center',weight='bold')
f.text(.045,.065,'The first five columns show error patterns. A 1 marks a flipped bit. Both systems flip each bit 25% of the time.',fontsize=11)
save(f,'choices.png')
f=fig('How much does another observation help?',
      'Exact probability of recovering the current symbol with one guess. Both systems start with the same information.',4.8)
for i,(mode,title) in enumerate([('frozen','Same error repeated'),('fresh','Fresh errors'),('reset','Fresh errors + changing target')]):
    ax=f.add_axes([.078+i*.316,.19,.25,.47],facecolor=bg)
    ax.set_ylim(0,1.05);ax.set_yticks([0,.25,.5,.75,1],['0','25','50','75','100'] if i==0 else ['']*5)
    ax.set_xticks(range(1,7));ax.grid(axis='y',color='#dbe2e6');ax.set_title(title,fontsize=12,weight='bold',color=ink)
    for name,color in [('A',teal),('B',gold)]:
        data=[float(r['top1']) for r in load('dynamics') if r['law']==name and r['mode']==mode]
        ax.plot(range(1,7),data,marker='o',color=color,lw=2.5)
f.text(.045,.05,'A',weight='bold',color=teal);f.text(.08,.05,'B',weight='bold',color=gold)
f.text(.14,.05,'Horizontal axis shows observations. Vertical axis shows optimal accuracy (%).',color=muted)
save(f,'time.png')
f=fig('Which half of the image do you keep?',
      'Each trial keeps exactly 32 of 64 pixels. Every pixel has a 50% chance of being visible.',4.7)
i,j=np.indices((8,8))
for k,(key,m,title) in enumerate([('horizontal',i<4,'Top or bottom'),('vertical',j<4,'Left or right'),
                        ('diagonal',(i<4)==(j<4),'Opposite corners'),('checkerboard',(i+j)%2==0,'Checkerboard')]):
    ax=f.add_axes([.058+.235*k,.325,.18,.37])
    ax.pcolormesh(m,edgecolors=bg,lw=1,cmap=ListedColormap(['#dbe4e8',teal]));ax.axis('off')
    x=.148+.235*k
    f.text(x,.245,title,ha='center',weight='bold')
    item=next(r for r in load('fixed_pixels') if r['model']=='svm' and r['layout']==key)
    f.text(x,.145,f"{100*float(item['accuracy']):.2f}%",ha='center',weight='bold',color=teal,fontsize=18)
f.text(.045,.042,'Test accuracy on 1,797 handwritten digits. We trained an SVM for each half and averaged the two scores.',size=11)
save(f,'pixels.png')
