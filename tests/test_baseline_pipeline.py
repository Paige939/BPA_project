import cv2
import numpy as np
import pandas as pd
import pytest

from baseline.prepare_data import prepare
from baseline.report import make_report
from baseline.sample_dogs import PAPER_12


def test_cached_pairs_without_download(tmp_path):
    root=tmp_path/"data"
    for d in ("orig","hayao"):
        (root/d).mkdir(parents=True)
    image=np.zeros((8,8,3),np.uint8)
    for name in PAPER_12+[f"n99999999_{i}" for i in range(338)]:
        assert cv2.imwrite(str(root/"orig"/f"{name}.jpg"),image)
        assert cv2.imwrite(str(root/"hayao"/f"{name}_Hayao.jpg"),image)
    prepare(root,tmp_path/"external")
    assert not (tmp_path/"external").exists()
    (root/"hayao"/f"{PAPER_12[0]}_Hayao.jpg").unlink()
    with pytest.raises(ValueError,match="matched sets differ"):
        prepare(root,tmp_path/"external")


def test_table1_report(tmp_path):
    root=tmp_path/"data"
    bpa=tmp_path/"bpa"
    for d in (root/"orig",root/"hayao",bpa):
        d.mkdir(parents=True)
    image=np.full((16,16,3),120,np.uint8)
    rows=[]
    # Synthetic rows verify the reporting code, not empirical model performance.
    for name in PAPER_12:
        assert cv2.imwrite(str(root/"orig"/f"{name}.jpg"),image)
        assert cv2.imwrite(str(root/"hayao"/f"{name}_Hayao.jpg"),image)
        assert cv2.imwrite(str(bpa/f"{name}_BPA.jpg"),image)
        rows.append({"image":name,"conventional":.5,"proposed":.3})
    csv=tmp_path/"metrics.csv"
    pd.DataFrame(rows).to_csv(csv,index=False)
    out=tmp_path/"figures"
    table=make_report(csv,root,bpa,out)
    assert len(table)==13
    assert table.iloc[-1]["image"]=="Average"
    assert table.iloc[-1]["our_difference"]==pytest.approx(.2)
    for file in ("table1_ours_vs_paper.csv","table1_ours_vs_paper.png","table1_bars.png","paper12_all.png"):
        assert (out/file).stat().st_size>0
