from pathlib import Path
import csv
import cv2
import numpy as np
import pytest
from bpa_project.data import build_manifest,load_manifest
from baseline.sample_dogs import PAPER_12

def test_manifest_real_counts_and_hash(tmp_path):
    for d in ["orig","hayao"]: (tmp_path/d).mkdir()
    names=PAPER_12+[f"n99999999_{i}" for i in range(338)]
    for name in names:
        z=np.zeros((8,8,3),np.uint8)
        cv2.imwrite(str(tmp_path/"orig"/(name+".png")),z)
        cv2.imwrite(str(tmp_path/"hayao"/(name+"_Hayao.png")),z)
    mf=tmp_path/"split.csv"; rows=build_manifest(tmp_path,mf)
    assert {s:sum(r["split"]==s for r in rows) for s in ["reference","dev","test"]}=={"reference":12,"dev":50,"test":288}
    assert rows==load_manifest(tmp_path,mf)
    with (tmp_path/rows[0]["orig"]).open("ab") as f: f.write(b"changed")
    with pytest.raises(ValueError,match="changed"): load_manifest(tmp_path,mf)
