from dataclasses import replace
import numpy as np
import pytest
import cv2
from bpa_project.method import Prepared,Params,METHODS,lab,gradient
from baseline.bpa_eval import bpa

def pair():
    rng=np.random.default_rng(2026)
    return tuple(rng.integers(0,256,(64,72,3),dtype=np.uint8) for _ in range(2))

def test_exact_original_baseline():
    for seed in range(8):
        rng=np.random.default_rng(seed)
        o,g=[rng.integers(0,256,(55,61,3),dtype=np.uint8) for _ in range(2)]
        p=Prepared(o,g)
        p.assert_legacy()
        np.testing.assert_array_equal(p.method("BPA"),bpa(o,g)[0])
def test_neutral_and_ablation_noops():
    p=Prepared(*pair()); init=Params()
    for at in [True,False]:
        for see in [True,False]:
            np.testing.assert_array_equal(p.run(at,True,see,replace(init,beta=0)),p.run(at,False,see,init))
        for eb in [True,False]:
            np.testing.assert_array_equal(p.run(at,eb,True,replace(init,lambda_=0)),p.run(at,eb,False,init))
    for m in METHODS:
        result=p.method(m)
        assert result.dtype==np.uint8 and result.shape==p.g.shape
def test_maps_and_percentile():
    p=Prepared(*pair()); cfg=Params()
    _,m=p.run(True,True,True,cfg,maps=True)
    assert m["threshold"]==pytest.approx(np.percentile(p.delta,cfg.q))
    assert m["alpha_color"].min()>=cfg.alpha_min-1e-6
    assert m["alpha_color"].max()<=cfg.alpha_max+1e-6
    assert np.all(m["alpha"]<=m["alpha_color"]+1e-6)
    assert np.all((m["see_mask"]>=0)&(m["see_mask"]<=1))
def test_flat_constant_and_lab_units():
    z=np.zeros((40,40,3),np.uint8)
    w=np.full_like(z,255)
    p=Prepared(z,w)
    np.testing.assert_allclose(p.delta,100,atol=1)
    assert not p.edge_roi.any()
    assert np.isfinite(p.run(True,True,True)).all()
    np.testing.assert_array_equal(gradient(w),np.zeros(z.shape[:2]))
def test_bad_parameters():
    for kwargs in [{"q":110},{"K":0},{"alpha_min":0.9},{"beta":1.1},{"lambda_":-1}]:
        with pytest.raises(ValueError): Params(**kwargs)
