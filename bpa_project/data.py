"""Deterministic frozen split, portable filenames and SHA256 verification."""
import csv, hashlib, random, re
from pathlib import Path
import cv2
from baseline.sample_dogs import PAPER_12

SIZES={"reference":12,"dev":50,"test":288}
FIELDS=["image","split","orig","cartoon","orig_sha256","cartoon_sha256"]
def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def image_files(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".jpg",".jpeg",".png"})

def identity(stem):
    return re.search(r"n\d{8}_\d+$",stem.lower()).group() if re.search(r"n\d{8}_\d+$",stem.lower()) else stem.lower()

def build_manifest(root, output, seed=0, demo=False):
    root=Path(root); output=Path(output)
    originals=image_files(root/"orig")
    carts=image_files(root/"hayao")
    cdict={}
    for p in carts:
        k=re.sub(r"_hayao$","",p.stem,flags=re.I).lower()
        if k in cdict: raise ValueError(f"duplicate cartoon: {k}")
        cdict[k]=p
    ids=[identity(p.stem) for p in originals]
    if len(set(ids))!=len(ids): raise ValueError("duplicate underlying image")
    if set(cdict)!=set(p.stem.lower() for p in originals):
        absent=set(p.stem.lower() for p in originals)-set(cdict)
        extra=set(cdict)-set(p.stem.lower() for p in originals)
        raise ValueError(f"matched sets differ: missing={sorted(absent)[:8]}, extra={sorted(extra)[:8]}")
    if demo:
        if len(originals)<6: raise ValueError("demo requires >= 6 pairs")
        refs=originals[:2]; rest=originals[2:]; n_dev=2
    else:
        if len(originals)!=350: raise ValueError(f"expected exactly 350 pairs, got {len(originals)}")
        refs=[p for p in originals if identity(p.stem) in PAPER_12]
        if set(identity(p.stem) for p in refs)!=set(PAPER_12):
            raise ValueError("missing one or more exact Table I image IDs")
        rest=[p for p in originals if p not in refs]; n_dev=50
    random.Random(seed).shuffle(rest)
    rows=[]
    for split,group in [("reference",refs),("dev",rest[:n_dev]),("test",rest[n_dev:])]:
        for p in sorted(group):
            g=cdict[p.stem.lower()]
            rows.append(dict(image=p.stem,split=split,orig=p.relative_to(root).as_posix(),
                             cartoon=g.relative_to(root).as_posix(),orig_sha256=sha(p),cartoon_sha256=sha(g)))
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
    return rows

def load_manifest(root, manifest, demo=False):
    with open(manifest,newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    keys=[identity(r["image"]) for r in rows]
    if len(keys)!=len(set(keys)): raise ValueError("duplicate manifest IDs")
    counts={s:sum(r["split"]==s for r in rows) for s in SIZES}
    if sum(counts.values())!=len(rows): raise ValueError("invalid split")
    if not demo and counts!=SIZES: raise ValueError(f"unexpected split sizes: {counts}")
    if not demo and {identity(r["image"]) for r in rows if r["split"]=="reference"}!=set(PAPER_12):
        raise ValueError("reference split does not match Table I")
    root=Path(root).resolve()
    # All paths must be portable and remain under the data root.
    for r in rows:
        for k in ("orig","cartoon"):
            p=(root/r[k]).resolve()
            if not p.is_relative_to(root) or not p.is_file() or sha(p)!=r[k+"_sha256"]:
                raise ValueError(f"missing or changed data file: {r[k]}")
    return rows

def read_pair(root,r):
    o=cv2.imread(str(Path(root)/r["orig"]),cv2.IMREAD_COLOR)
    g=cv2.imread(str(Path(root)/r["cartoon"]),cv2.IMREAD_COLOR)
    if o is None or g is None: raise ValueError(f"cannot decode {r['image']}")
    o=cv2.resize(o,(g.shape[1],g.shape[0]),interpolation=cv2.INTER_AREA)
    return o,g
