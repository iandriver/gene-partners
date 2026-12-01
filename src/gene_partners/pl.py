"""Plots of partner, module and TF results. All static functions return a Figure."""
from collections.abc import Mapping
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform


from ._matrix import _matrix


def _fig():
    return plt.subplots(figsize=(7, 4.4), layout="constrained")


def partners(table, seed, *, top=12):
    """Order rows by largest absolute r across groups and show signed scores."""
    t = table.loc[table.seed == seed].dropna(subset=["r"])
    genes = t.groupby("gene").r.apply(lambda v: v.abs().max()).nlargest(top).index
    fig, ax = _fig()
    groups = list(t.groupby("group", observed=True)) if "group" in t else [(seed, t)]
    for i,(label, rows) in enumerate(groups):
        offset = .55*((i+.5)/len(groups)-.5)
        ax.scatter(rows.set_index("gene").r.reindex(genes), np.arange(len(genes))+offset, label=str(label))
    ax.axvline(0, color=".7",lw=1)
    ax.set_yticks(range(len(genes)), genes)
    ax.invert_yaxis()
    ax.set(xlabel="Pearson r", title=f"Partners of {seed}")
    ax.legend()
    return fig


def pair(adata, seed, partner, *, layer=None):
    """Hexbin nonzero pairs and show zero margins as fractions of all cells."""
    x,y = _matrix(adata,[seed,partner],layer).T
    if not len(x) or not np.isfinite([x,y]).all():
        raise ValueError("Expression must be finite and contain cells")
    both = (x!=0)&(y!=0)
    fig,(ax,bars) = plt.subplots(1,2,figsize=(8,3.6),width_ratios=[2,1],layout="constrained")
    if both.any():
        artist = ax.hexbin(x[both],y[both],gridsize=32,mincnt=1,bins="log",cmap="viridis")
        fig.colorbar(artist,ax=ax,label="Cells per bin")
    ax.set(xlabel=seed,ylabel=partner,title="Both genes nonzero")
    fractions = [((x==0)&(y==0)).mean(), ((x!=0)&(y==0)).mean(), ((x==0)&(y!=0)).mean(), both.mean()]
    bars.barh(["Neither",f"{seed} only",f"{partner} only","Both"],fractions,color="#297a78")
    bars.set(xlim=(0,1),xlabel="Fraction of cells",title=f"{len(x):,} cells")
    return fig


def paired_change(pairs, seed, partner, *, labels=("Control","Treated")):
    t = pairs.loc[(pairs.seed==seed)&(pairs.gene==partner),["r_control","r_treated"]].dropna()
    if t.empty:
        raise ValueError("No complete donor pairs")
    fig,ax = _fig()
    ax.plot([0,1],t.to_numpy().T,"o-",color="#54878c",alpha=.55)
    ax.plot([0,1],t.median(),"D--",color="#8d4316",label="Condition median")
    ax.set_xticks([0,1],labels)
    ax.set(xlim=(-.25,1.25),ylabel="Within-donor Pearson r",title=f"{seed} and {partner} · {len(t)} paired donors")
    ax.legend()
    return fig


def ranking(scores: Mapping, *, genes):
    """Supply named Series of signed scores over each method's candidate universe."""
    fig,ax = _fig()
    labels=list(scores)
    ranks=pd.DataFrame({k:s.rank(ascending=False,method="min") for k,s in scores.items()})
    for gene in genes:
        line,=ax.plot(range(len(labels)),ranks.loc[gene],"o-",label=gene)
        for i,k in enumerate(labels):
            ax.annotate(f"{scores[k].get(gene,np.nan):.2f}",(i,ranks.loc[gene,k]),xytext=(4,3),
                        textcoords="offset points",color=line.get_color(),fontsize=8)
    ax.set_xticks(range(len(labels)),labels)
    ax.invert_yaxis()
    ax.set(ylabel="Rank by signed score",title="Partner ranks and method-specific scores")
    ax.legend(loc="center left",bbox_to_anchor=(1,0.5))
    return fig


def _module(adata, genes, layer):
    x = _matrix(adata,genes,layer)
    if len(x)<2 or x.shape[1]<2:
        raise ValueError("Modules require two genes and two cells")
    with np.errstate(invalid="ignore",divide="ignore"):
        r=np.corrcoef(x.T)
    return r,(x!=0).mean(axis=0),x.mean()


def module_preservation(control, treated, genes, *, layer=None, labels=("Control","Treated")):
    """Cluster control genes once and reuse that order in every panel."""
    genes=list(genes)
    a,da,_ = _module(control,genes,layer)
    b,db,_ = _module(treated,genes,layer)
    distance=np.clip(1-np.nan_to_num(a),0,2)
    np.fill_diagonal(distance,0)
    order=leaves_list(linkage(squareform(distance,checks=False),method="average"))
    fig,axes=plt.subplots(1,4,figsize=(13,4.4),width_ratios=[1,1,1,.45],layout="constrained")
    cmap=plt.get_cmap("RdBu_r").with_extremes(bad=".75")
    for ax,m,title,limit in zip(axes,(a,b,b-a),[*labels,"Change in r"],(1,1,2)):
        im=ax.imshow(m[np.ix_(order,order)],vmin=-limit,vmax=limit,cmap=cmap)
        ax.set_xticks(range(len(order)),np.array(genes)[order],rotation=90,fontsize=7)
        ax.set_yticks(range(len(order)),np.array(genes)[order],fontsize=7)
        ax.set_title(title)
        fig.colorbar(im,ax=ax,orientation="horizontal",shrink=.7)
    im=axes[3].imshow(np.column_stack([da,db])[order],aspect="auto",vmin=0,vmax=1,cmap="Greens")
    axes[3].set_xticks([0,1],labels,rotation=90)
    axes[3].set_yticks([])
    axes[3].set_title("Nonzero\nfraction")
    fig.colorbar(im,ax=axes[3],orientation="horizontal")
    return fig


def module_changes(control, treated, modules, *, layer=None):
    """Activity is mean expression; coherence is median r on jointly estimable pairs."""
    fig,ax=_fig()
    for name,genes in modules.items():
        a,_,ma=_module(control,genes,layer)
        b,_,mb=_module(treated,genes,layer)
        mask=np.triu(np.isfinite(a)&np.isfinite(b),1)
        if mask.any():
            x,y=mb-ma,np.median(b[mask])-np.median(a[mask])
            ax.scatter(x,y)
            ax.annotate(name,(x,y),xytext=(5,3),textcoords="offset points")
    ax.axhline(0,color=".7",lw=1)
    ax.axvline(0,color=".7",lw=1)
    ax.margins(.25)
    ax.set(xlabel="Change in mean expression",ylabel="Change in median pairwise r",title="Module activity and coherence")
    return fig


def regulators(edges, target, *, correlation="r", stability=None):
    t=edges.loc[edges.target==target].copy()
    if "condition" not in t:
        t["condition"]="All cells"
    t["importance rank"]=t.groupby("condition").importance.rank(ascending=False,method="min")
    cols=["importance rank",correlation]+([stability] if stability else [])
    fig,axes=plt.subplots(1,len(cols),figsize=(3.4*len(cols),4),sharey=True,layout="constrained")
    genes=pd.Index(t.TF.unique())
    for ax,col in zip(axes,cols):
        for label,rows in t.groupby("condition",observed=True):
            ax.scatter(rows[col],genes.get_indexer(rows.TF),label=label)
        ax.set_xlabel(col)
    axes[0].set_yticks(range(len(genes)),genes)
    axes[0].invert_yaxis()
    axes[-1].legend()
    fig.suptitle(f"Candidate regulators of {target}")
    return fig


def evidence(table):
    """Each numeric evidence column has its own scale. Gray denotes unavailable evidence."""
    fig,axes=plt.subplots(1,len(table.columns),squeeze=False,figsize=(2*len(table.columns)+2,4),layout="constrained")
    for i,(ax,col) in enumerate(zip(axes[0],table.columns)):
        v=table[col].to_numpy(dtype=float)
        ax.imshow(v[:,None],aspect="auto",cmap=plt.get_cmap("Blues").with_extremes(bad=".85"))
        for j,value in enumerate(v):
            color="white" if np.isfinite(value) and ax.images[0].norm(value)>.6 else "black"
            ax.text(0,j,f"{value:.3g}" if np.isfinite(value) else "—",ha="center",va="center",color=color)
        ax.set_xticks([])
        ax.set_title(col,fontsize=10)
        ax.set_yticks(range(len(v)),table.index if i==0 else [""]*len(v))
    return fig


def donor_correlations(table, seed, *, partners, study="study", donor="group"):
    """Points are donor correlations and diamonds are study medians."""
    fig,ax=_fig()
    t=table.loc[(table.seed==seed)&table.gene.isin(partners)].dropna(subset=["r"])
    if t.duplicated([study,donor,"gene"]).any():
        raise ValueError("Expected one correlation per study, donor and partner")
    groups=list(t.groupby(study,observed=True))
    for i,(label,s) in enumerate(groups):
        y=pd.Index(partners).get_indexer(s.gene)+.55*((i+.5)/len(groups)-.5)
        dots=ax.scatter(s.r,y,alpha=.4,s=14)
        med=s.groupby("gene").r.median().reindex(partners)
        ax.scatter(med,np.arange(len(partners))+.55*((i+.5)/len(groups)-.5),marker="D",
                   color=dots.get_facecolor()[0,:3],label=str(label))
    ax.axvline(0,color=".7",lw=1)
    ax.set_yticks(range(len(partners)),partners)
    ax.invert_yaxis()
    ax.set(xlabel="Within-donor Pearson r",title=f"{seed} · diamonds show medians")
    ax.legend()
    return fig


def neighborhood(edges, target, *, hops=1, pair_images=None):
    """Standalone HTML of incoming TF edges, with fixed positions across conditions.

    Click a midpoint to inspect a pair PNG keyed by (condition, TF, target).
    """
    import base64
    import json
    from pathlib import Path
    import plotly.graph_objects as go

    if hops not in (1, 2):
        raise ValueError("Choose one or two upstream hops")
    t=edges.loc[edges.target==target].copy()
    if hops==2:
        t=edges.loc[edges.target.isin({target,*t.TF})].copy()
    if t.empty:
        raise ValueError(f"No edges for {target}")
    if "condition" not in t:
        t["condition"]="All cells"
    names=sorted((set(t.TF)|set(t.target))-{target})
    angles=np.linspace(0,2*np.pi,len(names),endpoint=False)
    coords=dict(zip(names,zip(np.cos(angles),np.sin(angles))))
    coords[target]=(0,0)
    fig=go.Figure()
    frames=[]
    images=[]
    for label,rows in t.groupby("condition",sort=False,observed=True):
        start=len(fig.data)
        for row in rows.itertuples():
            x,y=coords[row.TF]
            tx,ty=coords[row.target]
            fig.add_scatter(x=[x,tx],y=[y,ty],mode="lines",line=dict(color="#8ba5aa",width=2),
                            hoverinfo="skip",showlegend=False)
            img=(pair_images or {}).get((label,row.TF,row.target))
            images.append(base64.b64encode(Path(img).read_bytes()).decode() if img else None)
            fig.add_scatter(x=[.6*x+.4*tx],y=[.6*y+.4*ty],mode="markers",marker=dict(size=14,color="#a85421"),
                            customdata=[len(images)-1],text=[f"{row.TF} → {row.target} · importance {row.importance:.3g}"],
                            hoverinfo="text",showlegend=False)
        fig.add_scatter(x=[0]+[coords[n][0] for n in names],y=[0]+[coords[n][1] for n in names],
                        mode="markers+text",text=[target]+names,textposition="top center",
                        marker=dict(size=12,color="#226870"),showlegend=False,hoverinfo="skip")
        frames.append((str(label),start,len(fig.data)))
    buttons=[]
    for label,start,end in frames:
        mask=[start<=i<end for i in range(len(fig.data))]
        buttons.append(dict(label=label,method="update",args=[dict(visible=mask)]))
    for trace,visible in zip(fig.data,buttons[0]["args"][0]["visible"]):
        trace.visible=visible
    fig.update_layout(title=f"Candidate TFs predicting {target}",height=430,
                      xaxis=dict(visible=False,range=[-1.35,1.35]),yaxis=dict(visible=False,range=[-1.35,1.35]),
                      updatemenus=[dict(buttons=buttons)],margin=dict(t=65,b=10))
    script="""const graph=document.getElementById('{plot_id}');
    const panel=document.createElement('div'); graph.after(panel);
    panel.textContent='Click an orange edge marker to inspect its expression pair.';
    const images=IMAGES;
    graph.on('plotly_click', event=>{
      const p=event.points[0]; if(p.customdata==null)return;
      panel.replaceChildren(document.createTextNode(p.text));
      if(images[p.customdata]){const img=document.createElement('img');
      img.src='data:image/png;base64,'+images[p.customdata]; img.style.cssText='display:block;max-width:100%';
      panel.append(img);}
    });
    graph.on('plotly_buttonclicked',()=>panel.replaceChildren());"""
    return fig.to_html(include_plotlyjs=True,post_script=script.replace("IMAGES",json.dumps(images)))
