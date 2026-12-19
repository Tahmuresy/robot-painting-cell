#!/usr/bin/env python3
"""
data.py -- the challenge's per-dash visual dataset as one indexed table + torch Datasets.

Index: analysis/data/beads_{B,C,D}.csv (frozen-pipeline measurements) joined to the patch triples
dataset/<pl>/<capture>/patches/<id>_{before,after,newpaint}.png (96 x 96 mm, 0.5 mm/px, table-frame
aligned). Sessions: B1 (before the brush re-seat), B2, C, D -- one brush seating each.

Tasks
  seg:      (before, after) 6ch -> new-paint mask. All beads. Train B1+B2+C, test D.
  deposit:  before 3ch + dash-direction planes 2ch -> residual deposit offset (mm) after the
            session's analytic model c_sess + a_sess*d (fitted on the session's TRAIN clean beads).
            Clean beads only. The question: does local image context predict the ~1.2 mm bead
            scatter that the parametric model calls noise?
"""

import json
import os

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
CH = os.path.dirname(HERE)


def build_index():
    rows = []
    for pl in ("B", "C", "D"):
        d = pd.read_csv(os.path.join(CH, "analysis", "data", "beads_%s.csv" % pl))
        d["session"] = np.where(d.day == 1, "B1", pl) if pl == "B" else pl
        d["pdir"] = [os.path.join(CH, "dataset", pl, c, "patches") for c in d.capture]
        rows.append(d)
    D = pd.concat(rows, ignore_index=True)
    D.loc[(D.session == "B") & (D.day == 2), "session"] = "B2"
    for kind in ("before", "after", "newpaint"):
        D[kind] = [os.path.join(p, "%d_%s.png" % (i, kind)) for p, i in zip(D.pdir, D.id)]
    ok = D.apply(lambda r: all(os.path.exists(r[k]) for k in ("before", "after", "newpaint")), axis=1)
    D = D[ok].drop(columns=["pdir"]).reset_index(drop=True)
    return D


def session_models(D, train_sessions):
    """Joint LS fit offset = c + a*d per session, on that session's clean beads (train side only)."""
    out = {}
    for s in D.session.unique():
        c = D[(D.session == s) & D.clean]
        off = c[["c_x", "c_y"]].values
        dd = c[["dir_x", "dir_y"]].values
        A = np.zeros((2 * len(c), 3))
        A[0::2, 0] = 1
        A[1::2, 1] = 1
        A[0::2, 2] = dd[:, 0]
        A[1::2, 2] = dd[:, 1]
        sol, *_ = np.linalg.lstsq(A, off.reshape(-1), rcond=None)
        out[s] = {"c": sol[:2].tolist(), "a": float(sol[2]), "n": int(len(c)),
                  "fit_on": "clean beads of the session" + ("" if s in train_sessions else " (TEST session: used only to define the residual target, as the deployed system would after its probe cycle)")}
    return out


def residual_target(D, models):
    r = np.empty((len(D), 2))
    for s, m in models.items():
        k = (D.session == s).values
        dd = D.loc[k, ["dir_x", "dir_y"]].values
        r[k] = D.loc[k, ["c_x", "c_y"]].values - np.array(m["c"]) - m["a"] * dd
    return r


def _img(p):
    return cv2.imread(p, cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255.0


class SegSet(Dataset):
    def __init__(self, df, aug=False):
        self.df = df.reset_index(drop=True)
        self.aug = aug

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = np.concatenate([_img(r.before), _img(r.after)], -1)          # H W 6
        y = (cv2.imread(r.newpaint, cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32)[..., None]
        if self.aug:
            k = np.random.randint(4)
            x, y = np.rot90(x, k).copy(), np.rot90(y, k).copy()
            if np.random.rand() < 0.5:
                x, y = x[:, ::-1].copy(), y[:, ::-1].copy()
            x = np.clip(x * np.random.uniform(0.85, 1.15) + np.random.uniform(-0.05, 0.05), 0, 1)
        return torch.from_numpy(x).permute(2, 0, 1), torch.from_numpy(y).permute(2, 0, 1)


class DepositSet(Dataset):
    """before patch + constant dir planes -> residual (mm). Rotation augmentation rotates the
    image, the direction vector AND the target together (the physics is equivariant)."""

    def __init__(self, df, target, aug=False):
        self.df = df.reset_index(drop=True)
        self.t = target
        self.aug = aug

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = _img(r.before)
        d = np.array([r.dir_x, r.dir_y], np.float32)
        t = self.t[i].astype(np.float32).copy()
        if self.aug:
            k = np.random.randint(4)                 # 90-deg rotations keep the 0.5 mm grid exact
            img = np.rot90(img, k).copy()
            # image rows are table x, cols are table y; rot90 maps (x,y)->(y,-x) per step in array
            # space; apply the matching 2D rotation to d and t
            R = np.array([[0, 1], [-1, 0]], np.float32)
            for _ in range(k):
                d, t = R @ d, R @ t
            img = np.clip(img * np.random.uniform(0.85, 1.15) + np.random.uniform(-0.05, 0.05), 0, 1)
        planes = np.ones((*img.shape[:2], 2), np.float32) * d
        x = np.concatenate([img, planes], -1)
        return torch.from_numpy(x).permute(2, 0, 1), torch.from_numpy(t)


if __name__ == "__main__":
    D = build_index()
    print(D.groupby("session").agg(n=("id", "size"), clean=("clean", "sum")))
    m = session_models(D, {"B1", "B2", "C"})
    print(json.dumps(m, indent=1))
    r = residual_target(D[D.clean].reset_index(drop=True), m)
    print("clean residual rms per axis (mm):", np.sqrt((r ** 2).mean(0)).round(3),
          "2D:", float(np.sqrt((r ** 2).sum(1).mean())).__round__(3))
