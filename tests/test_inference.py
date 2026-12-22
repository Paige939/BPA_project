from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import csv
import json
import pytest
from bpa_project.__main__ import demo
from bpa_project.inference import configurations,sweep,lock,ablation
from bpa_project.method import Params,METHODS

def test_ofat_configurations():
    base=Params()
    settings,grid=configurations(base)
    assert len(grid)==31 and len(settings)==26
    assert settings["initial"]==base
    for cid,p in settings.items():
        difference=sum(asdict(p)[k]!=v for k,v in asdict(base).items())
        assert difference==(0 if cid=="initial" else 1)

def test_independent_dev_to_test(tmp_path):
    data=tmp_path/"data"; manifest=tmp_path/"split.csv"
    demo(SimpleNamespace(data_root=str(data),manifest=str(manifest)))
    args=SimpleNamespace(data_root=str(data),manifest=str(manifest),demo=True,
                         config="configs/initial.json",out=str(tmp_path/"dev"),
                         resume=False,qualitative=0)
    sweep(args)
    with open(tmp_path/"dev"/"outputs.csv",newline="") as f:
        results=list(csv.DictReader(f))
    assert len(results)==52 and {r["split"] for r in results}=={"dev"}
    lock_args=SimpleNamespace(dev_run=str(tmp_path/"dev"),demo=True,manifest=str(manifest),
                              config_id="not_evaluated",reason="Synthetic test only",
                              basis="qualitative_dev",out=str(tmp_path/"selected.json"))
    with pytest.raises(ValueError,match="evaluated"):
        lock(lock_args)
    lock_args.config_id="initial"; lock(lock_args)
    args.lock=lock_args.out; args.out=str(tmp_path/"test")
    ablation(args)
    with open(tmp_path/"test"/"outputs.csv",newline="") as f:
        results=list(csv.DictReader(f))
    assert len(results)==18 and {r["split"] for r in results}=={"test"}
    assert {r["method"] for r in results}==set(METHODS)
    assert json.loads((tmp_path/"test"/"metadata.json").read_text())["status"]=="complete"
