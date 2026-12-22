"""Qualitative method figures only; no evaluation metrics."""
import math
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .method import METHODS, GRID

def show(ax, image, title):
    ax.imshow(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
    ax.set_title(title,fontsize=10)
    ax.axis("off")

def comparison(orig, outputs, path, title):
    images={"Original photo":orig,**outputs}
    fig,axes=plt.subplots(2,5,figsize=(16,7))
    for ax,(name,img) in zip(axes.flat,images.items()):
        show(ax,img,name)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path,dpi=140,bbox_inches="tight")
    plt.close(fig)

def maps(orig, cart, output, values, path):
    fig,axes=plt.subplots(2,4,figsize=(14,7))
    for ax, image, name in zip(axes.flat[:3],[orig,cart,output],["Original","CartoonGAN","Full output"]):
        show(ax,image,name)
    for ax,key,label in zip(axes.flat[3:],["deltaE","alpha_color","edge","alpha","see_mask"],["CIE76 ΔE","Adaptive weight","Sobel edge map","Combined weight","SEE mask"]):
        hm=ax.imshow(values[key],cmap="magma",vmin=0,vmax=None if key=="deltaE" else 1)
        ax.axis("off"); ax.set_title(label); fig.colorbar(hm,ax=ax,shrink=.65)
    fig.tight_layout(); fig.savefig(path,dpi=140,bbox_inches="tight"); plt.close(fig)

def sensitivity_panels(orig,cart,outputs,grid,folder,stem):
    for param,values in GRID.items():
        links=[r for r in grid if r["parameter"]==param]
        items=[("Original",orig),("CartoonGAN",cart)]+[(f"{param} = {r['value']:g}",outputs[r["config_id"]]) for r in links]
        n=math.ceil(len(items)/4)
        fig,axes=plt.subplots(n,4,figsize=(13,3.5*n),squeeze=False)
        for ax,(name,img) in zip(axes.flat,items):
            show(ax,img,name)
        for ax in list(axes.flat)[len(items):]: ax.axis("off")
        fig.suptitle(f"Development set — {stem} — {param}")
        fig.tight_layout(); fig.savefig(folder/f"{stem}_{param}.png",dpi=135,bbox_inches="tight"); plt.close(fig)
