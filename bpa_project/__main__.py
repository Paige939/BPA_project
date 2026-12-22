"""Method-only experiment commands (no teammate evaluation modules)."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from .data import build_manifest,load_manifest,read_pair
from .method import Prepared
from .inference import preview,sweep,lock,ablation

def audit(args):
    rows=load_manifest(args.data_root,args.manifest,demo=args.demo)
    for row in rows:
        o,g=read_pair(args.data_root,row)
        Prepared(o,g).assert_legacy()
    print(f"PASS: original BPA equivalence on {len(rows)} aligned image pairs.")

def demo(args):
    root=Path(args.data_root)
    root.mkdir(parents=True,exist_ok=False)
    for folder in ["orig","hayao"]: (root/folder).mkdir()
    rng=np.random.default_rng(12)
    for i in range(6):
        g=np.full((72,96,3),220,dtype=np.uint8)
        cv2.rectangle(g,(8,8),(45,48),(30,40,240),-1)
        cv2.circle(g,(72,38),18,(40,180,30),-1)
        cv2.line(g,(1,65),(90,4),(20,20,20),3)
        o=cv2.GaussianBlur(g,(7,7),1.4).astype(np.float32)
        o+=rng.normal(0,4,o.shape).astype(np.float32)+np.array([12,0,-22])
        o=np.clip(o,0,255).astype(np.uint8)
        cv2.imwrite(str(root/"orig"/f"synthetic_{i}.png"),o)
        cv2.imwrite(str(root/"hayao"/f"synthetic_{i}_Hayao.png"),g)
    build_manifest(root,args.manifest,demo=True)
    print("Synthetic smoke test only. Not research data.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    def data(s):
        s.add_argument("--data-root",default="data")
        s.add_argument("--manifest",default="manifests/split.csv")
        s.add_argument("--demo",action="store_true")
    def gen(s):
        data(s); s.add_argument("--out",required=True); s.add_argument("--resume",action="store_true")
    def config(s):
        s.add_argument("--config",default="configs/initial.json")
    a=sub.add_parser("prepare"); data(a); a.add_argument("--seed",type=int,default=0)
    a=sub.add_parser("audit"); data(a)
    a=sub.add_parser("preview"); gen(a); config(a); a.add_argument("--limit",type=int,default=6)
    a=sub.add_parser("sensitivity"); gen(a); config(a); a.add_argument("--qualitative",type=int,default=2)
    a=sub.add_parser("lock"); a.add_argument("--manifest",default="manifests/split.csv")
    a.add_argument("--demo",action="store_true"); a.add_argument("--dev-run",required=True)
    a.add_argument("--config-id",required=True); a.add_argument("--reason",required=True)
    a.add_argument("--basis",choices=["qualitative_dev","teammate_dev_metrics"],default="qualitative_dev")
    a.add_argument("--out",default="configs/selected.json")
    a=sub.add_parser("ablation"); gen(a); a.add_argument("--lock",required=True); a.add_argument("--qualitative",type=int,default=6)
    a=sub.add_parser("demo"); a.add_argument("--data-root",default="data/demo"); a.add_argument("--manifest",default="data/demo_split.csv")
    args=p.parse_args()
    if args.cmd=="prepare":
        rows=build_manifest(args.data_root,args.manifest,args.seed,args.demo)
        print({s:sum(r["split"]==s for r in rows) for s in ("reference","dev","test")})
    else:
        if getattr(args,"qualitative",0)<0: raise ValueError("qualitative must be nonnegative")
        {"audit":audit,"preview":preview,"sensitivity":sweep,"lock":lock,"ablation":ablation,"demo":demo}[args.cmd](args)
if __name__=="__main__": main()
