"""Plot empirical certificate/direct cost ratios and thread speedups from archived pairs."""
import csv
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open(encoding='utf8',newline='') as stream:
        return list(csv.DictReader(stream))


def plot(folder):
    cells = read(folder/'cells.csv')
    scale = read(folder/'thread_scaling.csv')
    budgets = (2.5e-7, 2.5e-6, 2.5e-5)
    palette = ('#A34E28','#146B79','#383838')
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False})
    fig,axes=plt.subplots(1,2,figsize=(4.80,2.22),layout='constrained',sharey=True)
    h=[]
    for ax,(stage,title) in zip(axes,[('small','A  Sandstone volumes'),('slices','B  Sandstone slices')]):
        rows=[r for r in cells if r['stage']==stage]
        grids=sorted({int(r['n']) for r in rows})
        for i,budget in enumerate(budgets):
            values={int(r['n']):r for r in rows if float(r['budget'])==budget}
            points=[float(values[n]['median_ratio']) if int(values[n]['pairs'])==int(values[n]['planned'])
                    and values[n]['median_ratio'] else np.nan for n in grids]
            line,=ax.plot(grids,points,marker=('o','s','^')[i],ms=3.5,linewidth=1.2,
                          linestyle=('-','--',':')[i],color=palette[i],label=f'{budget:.1e}')
            if ax is axes[0]:h.append(line)
            for n in grids:
                r=values[n]
                if r['median_ratio'] and int(r['pairs'])<int(r['planned']):
                    ax.plot(n,float(r['median_ratio']),marker=('o','s','^')[i],ms=4,fillstyle='none',color=palette[i])
        ax.set_xticks(grids,labels=[str(x) for x in grids])
        ax.set_title(title,loc='left',fontsize=8)
        ax.set_xlabel('Cells per axis')
        ax.axhline(1,color='#777777',lw=.7)
        ax.set_yscale('log')
    axes[0].set_ylabel('Certified PCG / direct time')
    fig.legend(handles=h,loc='outside lower center',ncols=3,title='Absolute budget per outlet',frameon=False,
               columnspacing=1,handletextpad=.4,fontsize=7)
    fig.savefig(folder/'crossover_cost.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(4.8,2.15),layout='constrained',sharey=True)
    for ax,n in zip(axs,(48,64)):
        for method,color,marker,label in [('direct',palette[0],'s','Cholesky'),('certificate',palette[1],'o','Certified PCG')]:
            xs=[1,4,8];ys=[1.]
            for t in xs[1:]:
                matches=[float(r['speedup']) for r in scale if int(r['n'])==n and
                         int(r['threads'])==t and r['method']==method]
                ys.append(median(matches) if len(matches)==3 else np.nan)
                if matches:
                    ax.vlines(t,min(matches),max(matches),color=color,linewidth=.7)
            ax.plot(xs,ys,marker=marker,markersize=4,color=color,linewidth=1.1,label=label)
        ax.set_xticks([1,4,8]);ax.set_xlabel('Native thread limit')
        ax.axhline(1,color='#777777',lw=.7);ax.set_yscale('log')
        ax.set_title('$'+str(n)+'^3$ cells',fontsize=8)
    axs[0].set_ylabel('One-thread / limited time')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside lower center',ncols=2,frameon=False)
    fig.savefig(folder/'thread_scaling.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
