"""Independent generation of proposed-method outputs and qualitative evidence."""
from dataclasses import asdict,replace
from pathlib import Path
import csv, hashlib, json, random, sys
import cv2
import numpy as np
from .method import Prepared, Params, METHODS, GRID
from .data import sha,load_manifest,read_pair
from .visuals import comparison,maps,sensitivity_panels

FIELDS=["image","split","method","config_id","output_path","output_sha256","orig_path","cartoon_path","height","width"]
DIAGNOSTICS=["image","config_id","adaptive_threshold","correction_mask_fraction","mean_alpha_color","mean_alpha","mean_see_mask"]

def write_json(path,obj):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    tmp.replace(path)

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def write_csv(path,rows,fields):
    with open(path,"w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)

def fingerprint():
    root=Path(__file__).parent
    h=hashlib.sha256()
    for path in [root/name for name in ("method.py","data.py","inference.py","visuals.py")]+[root.parent/"baseline"/"bpa_eval.py",root.parent/"baseline"/"sample_dogs.py"]:
        h.update(path.name.encode("utf-8")); h.update(path.read_bytes())
    return h.hexdigest()

def read_params(path):
    data=read_json(path)
    return Params(**data.get("params",data))

def configurations(base):
    # One factor at a time; repeated initial values reference the same configuration.
    settings={"initial":base}
    ids={tuple(asdict(base).values()):"initial"}
    grid=[]
    for name,values in GRID.items():
        for v in values:
            p=replace(base,**{name:v})
            k=tuple(asdict(p).values())
            if k not in ids:
                cid=f"{name}_{v:g}".replace(".","p")
                ids[k]=cid; settings[cid]=p
            grid.append({"parameter":name,"value":v,"config_id":ids[k]})
    return settings,grid

def start_run(root,mode,metadata,resume):
    root=Path(root)
    record={"status":"running","mode":mode,**metadata}
    if resume:
        prior=read_json(root/"metadata.json")
        if prior!=record:
            raise ValueError("Resume requires identical settings, source, manifest and an unfinished run.")
    else:
        root.mkdir(parents=True,exist_ok=False)
        write_json(root/"metadata.json",record)
    (root/"checkpoints").mkdir(exist_ok=True)
    (root/"qualitative").mkdir(exist_ok=True)
    return root

def base_metadata(args):
    return {"manifest_sha256":sha(args.manifest),"source_sha256":fingerprint(),"demo":args.demo,
            "numpy":np.__version__,"opencv":cv2.__version__,"python":sys.version.split()[0]}

def finish_run(root,outputs,diags,n):
    write_csv(root/"outputs.csv",outputs,FIELDS)
    if diags:
        write_csv(root/"diagnostics.csv",diags,DIAGNOSTICS)
    metadata=read_json(root/"metadata.json")
    metadata.update(status="complete",n_images=n,n_outputs=len(outputs),outputs_sha256=sha(root/"outputs.csv"))
    write_json(root/"metadata.json",metadata)

def write_image(root,row,method,cid,image):
    # Paths are relative to the run directory; the input paths are relative to DATA_ROOT.
    stem=row["image"]
    rel=Path("images")/cid/method/(stem+".png")
    folder=root/rel.parent; folder.mkdir(parents=True,exist_ok=True)
    path=root/rel
    if not cv2.imwrite(str(path),image):
        raise OSError(f"Image write failed: {path}")
    return dict(image=stem,split=row["split"],method=method,config_id=cid,
                output_path=rel.as_posix(),output_sha256=sha(path),orig_path=row["orig"],
                cartoon_path=row["cartoon"],height=image.shape[0],width=image.shape[1])

def checkpoint(root,index,row,expected):
    path=root/"checkpoints"/f"{index:04d}.json"
    if not path.exists(): return None
    d=read_json(path)
    if len(d["outputs"])!=expected or any(r["image"]!=row["image"] for r in d["outputs"]):
        raise ValueError(f"Inconsistent checkpoint: {path}")
    for r in d["outputs"]:
        p=root/r["output_path"]
        if not p.is_file() or sha(p)!=r["output_sha256"]:
            raise ValueError(f"Checkpoint output missing or modified: {p}")
    return d

def save_checkpoint(root,index,outputs,diags):
    write_json(root/"checkpoints"/f"{index:04d}.json",{"outputs":outputs,"diagnostics":diags})

def method_diagnostics(row,cid,v):
    # Internal mask/weight summaries are not image-quality metrics.
    return dict(image=row["image"],config_id=cid,adaptive_threshold=float(v["threshold"]),
                correction_mask_fraction=float(v["correction_mask"].mean()),
                mean_alpha_color=float(v["alpha_color"].mean()),mean_alpha=float(v["alpha"].mean()),
                mean_see_mask=float(v["see_mask"].mean()))

def read_split(args,split):
    return [r for r in load_manifest(args.data_root,args.manifest,demo=args.demo) if r["split"]==split]

def preview(args):
    rows=read_split(args,"dev")
    if args.limit<1: raise ValueError("preview limit must be positive")
    rows=rows[:args.limit]
    p=read_params(args.config)
    root=start_run(args.out,"preview",{**base_metadata(args),"params":asdict(p),"split":"dev","limit":args.limit},args.resume)
    generate_methods(args,root,rows,p,"initial",len(rows),"Development preview — initial parameters")

def sweep(args):
    rows=read_split(args,"dev")
    p=read_params(args.config)
    settings,grid=configurations(p)
    root=start_run(args.out,"sensitivity",{**base_metadata(args),"params":asdict(p),"split":"dev","n_configurations":len(settings),"qualitative":args.qualitative},args.resume)
    write_csv(root/"configurations.csv",[{"config_id":cid,**asdict(v)} for cid,v in settings.items()],["config_id",*asdict(p)])
    write_csv(root/"sweep_grid.csv",grid,["parameter","value","config_id"])
    chosen=set(random.Random(2026).sample([r["image"] for r in rows],min(args.qualitative,len(rows))))
    all_outputs=[]; all_d=[]
    for index,row in enumerate(rows,1):
        prior=checkpoint(root,index,row,len(settings))
        if prior:
            all_outputs.extend(prior["outputs"]); all_d.extend(prior["diagnostics"])
            print(f"Dev {index}/{len(rows)} resumed",flush=True); continue
        o,g=read_pair(args.data_root,row)
        pre=Prepared(o,g); pre.assert_legacy()
        out=[]; d=[]; imgs={}
        for cid,v in settings.items():
            result,values=pre.run(True,True,True,v,maps=True)
            out.append(write_image(root,row,"Full",cid,result))
            d.append(method_diagnostics(row,cid,values))
            if row["image"] in chosen: imgs[cid]=result
        if imgs:
            sensitivity_panels(o,g,imgs,grid,root/"qualitative",row["image"])
        save_checkpoint(root,index,out,d)
        all_outputs.extend(out); all_d.extend(d)
        print(f"Dev {index}/{len(rows)}: {len(settings)} candidates",flush=True)
    finish_run(root,all_outputs,all_d,len(rows))
    print(f"Generated {len(all_outputs)} development outputs. Choose a tested config using dev evidence, then lock it.")

def lock(args):
    dev=Path(args.dev_run)
    m=read_json(dev/"metadata.json")
    expected=2 if args.demo else 50
    if (m.get("status")!="complete" or m.get("mode")!="sensitivity" or
        m.get("split")!="dev" or m.get("n_images")!=expected or
        m.get("manifest_sha256")!=sha(args.manifest) or m.get("source_sha256")!=fingerprint() or
        m.get("demo")!=args.demo or m.get("outputs_sha256")!=sha(dev/"outputs.csv")):
        raise ValueError("Lock requires a completed development sweep from the same dataset and source.")
    settings,_=configurations(Params(**m["params"]))
    if args.config_id not in settings:
        raise ValueError(f"Choose an evaluated configuration: {', '.join(settings)}")
    if not args.reason.strip():
        raise ValueError("Explain the selection using development-set evidence.")
    p=Path(args.out)
    if p.exists(): raise FileExistsError("A lock already exists. Do not change locked parameters after test generation.")
    p.parent.mkdir(parents=True,exist_ok=True)
    write_json(p,{"params":asdict(settings[args.config_id]),"config_id":args.config_id,
                 "selection_basis":args.basis,"reason":args.reason,"source_split":"dev","n_dev":expected,
                 "manifest_sha256":sha(args.manifest),"source_sha256":fingerprint(),
                 "dev_metadata_sha256":sha(dev/"metadata.json"),"dev_outputs_sha256":sha(dev/"outputs.csv"),
                 "demo":args.demo})
    print("Locked",args.config_id,asdict(settings[args.config_id]))

def ablation(args):
    rows=read_split(args,"test")
    selected=read_json(args.lock)
    expected=2 if args.demo else 50
    if (selected.get("source_split")!="dev" or selected.get("n_dev")!=expected or
        selected.get("manifest_sha256")!=sha(args.manifest) or selected.get("source_sha256")!=fingerprint() or
        selected.get("demo")!=args.demo):
        raise ValueError("Lock must come from the completed matching development sweep.")
    p=Params(**selected["params"]); cid=selected["config_id"]
    root=start_run(args.out,"ablation",{**base_metadata(args),"params":asdict(p),"split":"test","config_id":cid,
                    "lock_sha256":sha(args.lock),"qualitative":args.qualitative},args.resume)
    generate_methods(args,root,rows,p,cid,args.qualitative,"Held-out test — locked development parameters")

def generate_methods(args,root,rows,p,cid,qualitative,title):
    chosen=set(random.Random(2026).sample([r["image"] for r in rows],min(qualitative,len(rows))))
    all_outputs=[]; all_d=[]
    for index,row in enumerate(rows,1):
        prior=checkpoint(root,index,row,len(METHODS))
        if prior:
            all_outputs.extend(prior["outputs"]); all_d.extend(prior["diagnostics"])
            print(f"{row['split']} {index}/{len(rows)} resumed",flush=True); continue
        o,g=read_pair(args.data_root,row); pre=Prepared(o,g); pre.assert_legacy()
        imgs={name:pre.method(name,p) for name in METHODS}
        output,values=pre.run(True,True,True,p,maps=True)
        imgs["Full"]=output
        out=[write_image(root,row,name,cid,img) for name,img in imgs.items()]
        d=[method_diagnostics(row,cid,values)]
        if row["image"] in chosen:
            comparison(o,imgs,root/"qualitative"/f"{row['image']}_comparison.png",title)
            maps(o,g,output,values,root/"qualitative"/f"{row['image']}_maps.png")
        save_checkpoint(root,index,out,d)
        all_outputs.extend(out); all_d.extend(d)
        print(f"{row['split']} {index}/{len(rows)}: {len(METHODS)} methods",flush=True)
    finish_run(root,all_outputs,all_d,len(rows))
    print(f"Generated {len(all_outputs)} method outputs for {len(rows)} images.")
