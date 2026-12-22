"""AT/EB/SEE with the exact supplied BPA HSV rules.

Image convention: uint8 BGR, aligned shape. CIE76 uses float OpenCV Lab
(L* in 0..100; a*, b* signed), not uint8 encoded Lab.
"""
from dataclasses import dataclass, asdict
import cv2
import numpy as np
from baseline.bpa_eval import bpa

@dataclass(frozen=True)
class Params:
    q: float = 75
    K: float = 30
    alpha_min: float = 0.1
    alpha_max: float = 0.5
    beta: float = 0.8
    lambda_: float = 0.4

    def __post_init__(self):
        if not all(np.isfinite(v) for v in asdict(self).values()):
            raise ValueError("all parameters must be finite")
        if not (0 <= self.q <= 100 and self.K > 0 and
                0 <= self.alpha_min <= self.alpha_max <= 1 and
                0 <= self.beta <= 1 and 0 <= self.lambda_ <= 1):
            raise ValueError(f"invalid parameters: {self}")

METHODS = {
    "CartoonGAN": None,
    "BPA": (False, False, False),
    "AT": (True, False, False),
    "EB": (False, True, False),
    "SEE": (False, False, True),
    "AT_EB": (True, True, False),
    "AT_SEE": (True, False, True),
    "EB_SEE": (False, True, True),
    "Full": (True, True, True),
}
GRID = {"q": [50,60,75,85,95], "K": [10,20,30,40,50],
        "alpha_min": [0,0.05,0.1,0.2], "alpha_max": [0.3,0.4,0.5,0.6,0.7],
        "beta": [0,0.2,0.4,0.6,0.8,1.0], "lambda_": [0,0.2,0.4,0.6,0.8,1.0]}

def validate_pair(o, g):
    if o.shape != g.shape or o.ndim != 3 or o.shape[2] != 3 or o.dtype != np.uint8 or g.dtype != np.uint8:
        raise ValueError("expected aligned uint8 BGR images")

def lab(image):
    return cv2.cvtColor(image.astype(np.float32)/255., cv2.COLOR_BGR2LAB)

def gradient(image):
    gray = cv2.cvtColor(image.astype(np.float32)/255., cv2.COLOR_BGR2GRAY)
    x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.hypot(x,y)

def hsv_correct(cart, mask):
    # Identical to the supplied baseline/bpa_eval.py, except the mask is supplied.
    hsv = cv2.cvtColor(cart, cv2.COLOR_BGR2HSV).astype(np.float32)
    h,s = hsv[...,0],hsv[...,1]
    s[mask & ((h <= 10) | (h >= 170))] *= 0.7
    s[mask & (h >= 35) & (h <= 85)] *= 0.4
    return cv2.cvtColor(np.clip(hsv,0,255).astype(np.uint8),cv2.COLOR_HSV2BGR)

def uint8_round(image):
    return np.rint(np.clip(image,0,255)).astype(np.uint8)

class Prepared:
    """Precompute invariant maps once per image pair for every comparison."""
    def __init__(self, orig, cart):
        validate_pair(orig,cart)
        self.o,self.g = orig,cart
        self.of,self.gf = orig.astype(np.float32),cart.astype(np.float32)
        self.lab_o = lab(orig)
        self.delta = np.linalg.norm(self.lab_o-lab(cart),axis=2)
        self.fixed_mask = np.linalg.norm(self.of-self.gf,axis=2)>50.
        self.fixed_corrected = hsv_correct(cart,self.fixed_mask)
        self.gg = gradient(cart)
        self.scale = max(float(np.percentile(self.gg,99)),1e-8)
        self.eg = np.clip(self.gg/self.scale,0,1)
        self.edge_roi = (self.eg >= 0.5) & (self.gg > 1e-8)

    def run(self, at, eb, see, p=Params(), maps=False):
        # The original baseline is blend(orig, HSV_corrected_cartoon, 0.5).
        # Define the effective color candidate Ic = Io + C - Ig, where C is
        # HSV-corrected cartoon. This algebra reconciles proposal Eq. (7)
        # with the supplied baseline; Ic is a float correction direction,
        # not necessarily a displayable RGB image.
        if at:
            threshold = float(np.percentile(self.delta,p.q))
            mask = self.delta > threshold
            d = np.clip((self.delta-threshold)/p.K,0,1)
            ac = p.alpha_min + (p.alpha_max-p.alpha_min)*d
            corrected = hsv_correct(self.g,mask)
        else:
            threshold = 50.0
            mask = self.fixed_mask
            ac = np.full(self.delta.shape,0.5,dtype=np.float32)
            corrected = self.fixed_corrected
        ae = 1-p.beta*self.eg if eb else np.ones_like(self.eg)
        alpha = ac*ae
        candidate = self.of+corrected.astype(np.float32)-self.gf
        blend = uint8_round(self.gf+alpha[...,None]*(candidate-self.gf))
        # Use one shared scale, as specified in Eq. (8).
        eb_map = np.clip(gradient(blend)/self.scale,0,1)
        mask_see = self.eg*np.maximum(0,self.eg-eb_map)
        out = uint8_round(blend.astype(np.float32)*(1-p.lambda_*mask_see[...,None])) if see else blend
        if maps:
            return out, {"deltaE":self.delta,"threshold":threshold,"correction_mask":mask,
                         "alpha_color":ac,"edge":self.eg,"alpha_edge":ae,"alpha":alpha,
                         "see_mask":mask_see,"blend":blend,"corrected":corrected}
        return out

    def method(self,name,p=Params()):
        flags=METHODS[name]
        return self.g.copy() if flags is None else self.run(*flags,p)

    def assert_legacy(self):
        expected,corrected,mask=bpa(self.o,self.g)
        actual=self.method("BPA")
        if not np.array_equal(expected,actual):
            raise AssertionError(f"BPA mismatch max absolute error={np.abs(expected.astype(int)-actual.astype(int)).max()}")
        if not np.array_equal(corrected,self.fixed_corrected) or not np.array_equal(mask,self.fixed_mask):
            raise AssertionError("legacy HSV/mask mismatch")
