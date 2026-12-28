#!/usr/bin/env python3
"""Rebuilds ../scan-index.bin, the picture index that lets the app recognise cards in photos.

Run it when new sets come out:
    pip install numpy scipy opencv-python-headless
    python3 tools/build-index.py [folder for downloaded pictures]
Then raise the ?v= number after scan-index.bin in index.html, so phones fetch the new file.

It downloads each English card picture from TCGdex once (about 430 MB), learns which picture
differences matter by comparing clean pictures with simulated phone photos of them (LDA),
and stores a 96-number fingerprint per card.
"""
import json, os, struct, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from scipy.linalg import eigh

W, H, K = 32, 44, 96                      # must match scan.js
LIMIT = {"sure": 0.55, "maybe": 0.72}     # match distance: ticked for you / shown at all
API = "https://api.tcgdex.net/v2/en"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scan-index.bin")
DIR = sys.argv[1] if len(sys.argv) > 1 else "card-pictures"
cv2.setNumThreads(1)


def fetch(url):
    for wait in (1, 3, 0):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "card-binder-index"}), timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
        except OSError: pass
        time.sleep(wait)
    return None


def download():
    digital = {s["id"] for s in json.loads(fetch(API + "/series/tcgp"))["sets"]}  # phone game only
    cards = [c for c in json.loads(fetch(API + "/cards")) if c.get("image") and c["id"][:-len(c["localId"]) - 1] not in digital]
    def one(c):
        f = os.path.join(DIR, c["id"] + ".webp")
        if not os.path.exists(f):
            b = fetch(c["image"] + "/low.webp")
            if not b: return None
            open(f, "wb").write(b)
        return c["id"]
    with ThreadPoolExecutor(12) as ex: return sorted(filter(None, ex.map(one, cards)))


def load(f):
    im=cv2.imread(f,cv2.IMREAD_UNCHANGED)
    if im is None:return None
    if im.ndim==2:im=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
    if im.shape[2]==4:
        a=im[...,3:]/255.;im=(im[...,:3]*a+128*(1-a)).astype(np.uint8)
    return cv2.resize(im,(128,176),interpolation=cv2.INTER_AREA)[...,::-1].copy()


def norm(v):  # v: HxWx3 float
    v=v-v.mean((0,1));return (v/(np.sqrt((v**2).mean())+4)).ravel().astype(np.float32)


def small(im):return cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)


def photo(im, r):  # a simulated phone photo of a card
    h,w=176,128;s=np.float32([[0,0],[w,0],[w,h],[0,h]])
    m=r.uniform(-.045,.02);d=s+np.float32([[m*w,m*h],[-m*w,m*h],[-m*w,-m*h],[m*w,-m*h]])+r.normal(0,.014,(4,2)).astype(np.float32)*w
    bg=r.integers(0,255,3).tolist()
    o=cv2.warpPerspective(im,cv2.getPerspectiveTransform(d,s),(w,h),borderMode=cv2.BORDER_CONSTANT,borderValue=bg).astype(np.float32)
    if r.random()<.6:o=cv2.GaussianBlur(o,(0,0),r.uniform(.4,2))
    o=255*(o/255)**r.uniform(.6,1.6)*r.uniform(.55,1.15)*r.uniform(.8,1.2,3)
    y,x=np.mgrid[0:h,0:w].astype(np.float32);a=r.uniform(0,6.28)
    o*=(1+r.uniform(0,.45)*((x/w-.5)*np.cos(a)+(y/h-.5)*np.sin(a)))[...,None]
    if r.random()<.45: # glare
        cx,cy=r.uniform(0,w),r.uniform(0,h);sx,sy=r.uniform(6,30),r.uniform(6,45);o+=(r.uniform(40,200)*np.exp(-((x-cx)/sx)**2-((y-cy)/sy)**2))[...,None]
    if r.random()<.35: # foil bands
        p=(x*np.cos(a)+y*np.sin(a))/r.uniform(15,50);o+=r.uniform(8,35)*np.stack([np.sin(p+q) for q in(0,2.1,4.2)],-1)
    o+=r.uniform(0,25)
    return np.clip(o+r.normal(0,r.uniform(0,8),o.shape),0,255).astype(np.uint8)


def main():
    os.makedirs(DIR, exist_ok=True)
    ids = download()
    with ThreadPoolExecutor(4) as ex: ims = list(ex.map(lambda i: load(os.path.join(DIR, i + ".webp")), ids))
    ids, ims = zip(*[(i, m) for i, m in zip(ids, ims) if m is not None])
    print(len(ids), "pictures")
    X = np.stack([norm(small(i)) for i in ims]); mu = X.mean(0)

    def noise(seed):
        r = np.random.default_rng(seed); idx = r.permutation(len(X))[:7000]; D = np.zeros((W * H * 3,) * 2)
        for part in np.array_split(idx, 14):
            d = np.stack([norm(small(photo(ims[k], r))) - X[k] for k in part]); D += d.T.astype(np.float64) @ d
        return D / len(idx)
    with ThreadPoolExecutor(4) as ex: Sw = sum(ex.map(noise, range(4))) / 4
    Sw += np.eye(len(Sw)) * np.trace(Sw) / len(Sw) * .05
    V = eigh(np.cov((X - mu).T), Sw, subset_by_index=[len(Sw) - K, len(Sw) - 1])[1][:, ::-1].astype(np.float32)

    F = (X - mu) @ V; F /= np.linalg.norm(F, axis=1)[:, None]
    vs = np.abs(V.T).max(1) / 127; Vq = np.rint(V.T / vs[:, None]).astype(np.int8)
    fs = float(np.abs(F).max() / 127); Fq = np.rint(F / fs).astype(np.int8)
    head = json.dumps({"v": 1, "dims": K, "ids": ids, "offset": ((Vq * vs[:, None]) @ mu).round(5).tolist(),
                       "vScale": [float(f"{x:.6g}") for x in vs], "fScale": fs, "limit": LIMIT}, separators=(",", ":")).encode()
    with open(OUT, "wb") as f: f.write(struct.pack("<I", len(head)) + head + Vq.tobytes() + Fq.tobytes())
    print("wrote", os.path.normpath(OUT))


main()
