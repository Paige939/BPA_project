"""Recreate the supplied notebook's Table I comparison and qualitative figures."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from baseline.bpa_eval import find_cartoon
from bpa_project.data import identity
from baseline.sample_dogs import PAPER_12

# Paper Table I values supplied with the original baseline notebook.
PAPER = dict(zip(PAPER_12, [(0.335,0.181),(0.479,0.267),(0.466,0.249),
                           (0.521,0.302),(0.514,0.235),(0.477,0.260),
                           (0.383,0.208),(0.446,0.393),(0.537,0.326),
                           (0.404,0.201),(0.437,0.237),(0.499,0.240)]))

def make_report(csv_path, data_root, bpa_dir, out_dir):
    root=Path(data_root); bpa_dir=Path(bpa_dir); out=Path(out_dir)
    out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(csv_path)
    df=df[df["image"]!="Average"].copy()
    df["id"]=df["image"].map(identity)
    t=df[df["id"].isin(PAPER)].copy()
    if len(t)!=12 or set(t["id"])!=set(PAPER):
        raise ValueError("Expected exactly the 12 Table I reference IDs in the baseline CSV.")
    t["paper_cartoon"]=t["id"].map(lambda k:PAPER[k][0])
    t["paper_bpa"]=t["id"].map(lambda k:PAPER[k][1])
    t["our_difference"]=t["conventional"]-t["proposed"]
    t["paper_difference"]=t["paper_cartoon"]-t["paper_bpa"]
    t=t.sort_values("image").reset_index(drop=True)
    columns=["image","conventional","paper_cartoon","proposed","paper_bpa","our_difference","paper_difference"]
    table=t[columns].rename(columns={"conventional":"our_cartoon","proposed":"our_bpa"})
    table=pd.concat([table,pd.DataFrame([{"image":"Average",**table.iloc[:,1:].mean().to_dict()}])],ignore_index=True)
    table.to_csv(out/"table1_ours_vs_paper.csv",index=False)

    labels=[i.rsplit("_",2)[0].replace("_"," ").title() for i in t["image"]]
    fig,ax=plt.subplots(figsize=(12,5.5))
    ax.axis("off")
    formatted=[[label, *[f"{v:.3f}" for v in values]] for label,values in zip(labels+["Average"],table.iloc[:,1:].to_numpy())]
    rendered=ax.table(cellText=formatted,colLabels=["Dog","GAN (ours)","GAN (paper)","BPA (ours)","BPA (paper)","Diff. (ours)","Diff. (paper)"],cellLoc="center",loc="center",colWidths=[.25]+[.125]*6)
    rendered.auto_set_font_size(False); rendered.set_fontsize(9); rendered.scale(1,1.3)
    for (ri,ci),cell in rendered.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if ri in (0,len(table)): cell.set_text_props(weight="bold")
        if ri==0: cell.set_facecolor("#f2f2f2")
    ax.set_title("Table I reproduction: LPIPS (lower is closer to input)")
    fig.tight_layout(); fig.savefig(out/"table1_ours_vs_paper.png",dpi=160,bbox_inches="tight"); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,0.52*len(t)+2),sharey=True)
    y=np.arange(len(t))
    for ax,our,paper,title in zip(axes,["conventional","proposed"],["paper_cartoon","paper_bpa"],["CartoonGAN","Original BPA"]):
        ax.barh(y-.18,t[our],height=.34,label="Our reproduction",color="#257de0")
        ax.barh(y+.18,t[paper],height=.34,label="Paper Table I",color="#f47230")
        ax.set_title(title); ax.set_xlabel("LPIPS (lower is closer to input)")
        ax.set_yticks(y,labels); ax.grid(axis="x",alpha=.2)
    axes[0].invert_yaxis()
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out/"table1_bars.png",dpi=180,bbox_inches="tight")
    plt.close(fig)

    fig,axes=plt.subplots(len(t),3,figsize=(10,3*len(t)),squeeze=False)
    for j,row in t.iterrows():
        stem=row["image"]
        p=root/"orig"/f"{stem}.jpg"
        cp=find_cartoon(root/"hayao",stem)
        bp=bpa_dir/f"{stem}_BPA.jpg"
        o=cv2.imread(str(p)); g=cv2.imread(str(cp)) if cp is not None else None
        b=cv2.imread(str(bp))
        if any(x is None for x in [o,g,b]):
            plt.close(fig)
            raise FileNotFoundError(f"Missing photo, cartoon, or BPA image for {stem}")
        o=cv2.resize(o,(g.shape[1],g.shape[0]),interpolation=cv2.INTER_AREA)
        ims=[o,g,b]
        titles=["Original",f"CartoonGAN | {row.conventional:.3f}",f"BPA | {row.proposed:.3f}"]
        for k,(img,title) in enumerate(zip(ims,titles)):
            axes[j,k].imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
            axes[j,k].set_title(f"{labels[j]} — {title}",fontsize=9)
            axes[j,k].axis("off")
        single,axs=plt.subplots(1,3,figsize=(10,3.2))
        for ax,img,title in zip(axs,ims,titles):
            ax.imshow(cv2.cvtColor(img,cv2.COLOR_BGR2RGB)); ax.set_title(title); ax.axis("off")
        single.suptitle(labels[j]); single.tight_layout()
        single.savefig(out/f"{stem}.png",dpi=150,bbox_inches="tight"); plt.close(single)
    fig.tight_layout()
    fig.savefig(out/"paper12_all.png",dpi=120,bbox_inches="tight")
    plt.close(fig)
    return table

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv",required=True)
    p.add_argument("--data-root",default="data")
    p.add_argument("--bpa-dir",required=True)
    p.add_argument("--out",required=True)
    a=p.parse_args()
    print(make_report(a.csv,a.data_root,a.bpa_dir,a.out).to_string(index=False))

if __name__=="__main__":
    main()
