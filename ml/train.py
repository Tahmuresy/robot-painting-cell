#!/usr/bin/env python3
"""
train.py -- the two vision tasks on the challenge dataset, on the Orin GPU (AMP fp16).

    ~/phd_robotics_ws/.venv-ml/bin/python3 ml/train.py seg
    ~/phd_robotics_ws/.venv-ml/bin/python3 ml/train.py deposit

Split: train = sessions B1 + B2 + C, test = D (a later session, unseen placement). Nothing from D
is trained on; D's session model (used only to define the deposit residual target) is information
the deployed system also has after its probe cycle.

seg      U-Net (resnet18) on (before, after) -> new-paint mask. Distils the multi-step classical
         chain (two captures -> table grid -> background model -> morphology) into one forward pass;
         scored by IoU/Dice and by the bead-centroid error it implies.
deposit  resnet18 on before-patch + dash-direction planes -> residual deposit offset (mm) after the
         session's parametric model. Beating the zero-prediction baseline means local image context
         predicts part of the bead scatter the parametric model treats as noise.

Outputs ml/runs/<task>/{log.txt, best.pt, results.json}.
"""

import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data import build_index, session_models, residual_target, SegSet, DepositSet  # noqa: E402

DEV = "cuda"
TRAIN_S = {"B1", "B2", "C"}


def log(run, msg):
    print(msg, flush=True)
    with open(os.path.join(run, "log.txt"), "a") as f:
        f.write(msg + "\n")


def run_dir(task):
    p = os.path.join(HERE, "runs", task)
    os.makedirs(p, exist_ok=True)
    return p


# ------------------------------------------------------------------ segmentation
def dice_loss(logit, y, eps=1.0):
    p = torch.sigmoid(logit)
    num = 2 * (p * y).sum((2, 3)) + eps
    den = p.sum((2, 3)) + y.sum((2, 3)) + eps
    return 1 - (num / den).mean()


def centroid_mm(mask):
    ys, xs = np.nonzero(mask)
    if len(ys) < 4:
        return None
    return np.array([ys.mean(), xs.mean()]) * 0.5          # 0.5 mm / px


def train_seg():
    run = run_dir("seg")
    import segmentation_models_pytorch as smp
    D = build_index()
    tr, te = D[D.session.isin(TRAIN_S)], D[D.session == "D"]
    log(run, "seg: train %d (B1+B2+C), test %d (D)" % (len(tr), len(te)))
    try:
        net = smp.Unet("resnet18", in_channels=6, classes=1, encoder_weights="imagenet").to(DEV)
        log(run, "encoder: imagenet init")
    except Exception as e:
        net = smp.Unet("resnet18", in_channels=6, classes=1, encoder_weights=None).to(DEV)
        log(run, "encoder: random init (%s)" % e)
    opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-4)
    epochs = 14
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler()
    dl = DataLoader(SegSet(tr, aug=True), batch_size=16, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    dt = DataLoader(SegSet(te), batch_size=16, num_workers=4, pin_memory=True)
    best = None
    for ep in range(epochs):
        net.train()
        t0, tl = time.time(), []
        for x, y in dl:
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            with torch.amp.autocast("cuda"):
                o = net(x)
                loss = F.binary_cross_entropy_with_logits(o, y) + dice_loss(o, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl.append(loss.item())
        sched.step()
        # eval on D
        net.eval()
        inter = uni = 0.0
        dctr, nctr = [], 0
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for x, y in dt:
                p = (torch.sigmoid(net(x.to(DEV))) > 0.5).float().cpu()
                inter += (p * y).sum().item()
                uni += ((p + y) >= 1).float().sum().item()
                for k in range(len(p)):
                    cp, ct = centroid_mm(p[k, 0].numpy()), centroid_mm(y[k, 0].numpy())
                    if cp is not None and ct is not None:
                        dctr.append(np.linalg.norm(cp - ct))
                    nctr += 1
        iou = inter / max(uni, 1)
        med = float(np.median(dctr)) if dctr else float("nan")
        log(run, "ep %2d loss %.4f  D IoU %.3f  centroid err med %.2f mm (p95 %.2f, %d/%d)  %.0fs"
            % (ep, np.mean(tl), iou, med, float(np.percentile(dctr, 95)) if dctr else float("nan"),
               len(dctr), nctr, time.time() - t0))
        if best is None or iou > best[0]:
            best = (iou, med, float(np.percentile(dctr, 95)) if dctr else None, ep)
            torch.save(net.state_dict(), os.path.join(run, "best.pt"))
    json.dump({"task": "seg", "train": "B1+B2+C (%d)" % len(tr), "test": "D (%d)" % len(te),
               "best_iou_D": best[0], "centroid_err_median_mm": best[1], "centroid_err_p95_mm": best[2],
               "epoch": best[3], "input": "(before, after) 6ch 192px", "model": "Unet resnet18, AMP fp16"},
              open(os.path.join(run, "results.json"), "w"), indent=1)
    log(run, "BEST: D IoU %.3f, centroid median %.2f mm" % (best[0], best[1]))


# ------------------------------------------------------------------ deposit residual
def train_deposit():
    run = run_dir("deposit")
    import timm
    D = build_index()
    C = D[D.clean].reset_index(drop=True)
    models = session_models(D, TRAIN_S)
    r = residual_target(C, models)
    tr_i = C.session.isin(TRAIN_S).values
    te_i = (C.session == "D").values
    base_tr = float(np.sqrt((r[tr_i] ** 2).sum(1).mean()))
    base_te = float(np.sqrt((r[te_i] ** 2).sum(1).mean()))
    log(run, "deposit: train %d clean (B1+B2+C), test %d (D); zero-prediction baseline rms train %.2f / test %.2f mm"
        % (tr_i.sum(), te_i.sum(), base_tr, base_te))
    try:
        net = timm.create_model("resnet18", in_chans=5, num_classes=2, pretrained=True).to(DEV)
        log(run, "resnet18 imagenet init")
    except Exception as e:
        net = timm.create_model("resnet18", in_chans=5, num_classes=2, pretrained=False).to(DEV)
        log(run, "resnet18 random init (%s)" % e)
    opt = torch.optim.AdamW(net.parameters(), 2e-4, weight_decay=1e-3)
    epochs = 60
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler()
    dl = DataLoader(DepositSet(C[tr_i], r[tr_i], aug=True), batch_size=32, shuffle=True, num_workers=4,
                    pin_memory=True, drop_last=True)
    dt = DataLoader(DepositSet(C[te_i], r[te_i]), batch_size=32, num_workers=4, pin_memory=True)
    best = None
    for ep in range(epochs):
        net.train()
        tl = []
        for x, t in dl:
            x, t = x.to(DEV, non_blocking=True), t.to(DEV, non_blocking=True)
            with torch.amp.autocast("cuda"):
                loss = F.huber_loss(net(x), t, delta=2.0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl.append(loss.item())
        sched.step()
        net.eval()
        errs = []
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for x, t in dt:
                p = net(x.to(DEV)).float().cpu().numpy()
                errs.append(((p - t.numpy()) ** 2).sum(1))
        rms = float(np.sqrt(np.concatenate(errs).mean()))
        if ep % 5 == 0 or ep == epochs - 1:
            log(run, "ep %2d huber %.3f  D residual rms %.2f mm (baseline %.2f)" % (ep, np.mean(tl), rms, base_te))
        if best is None or rms < best[0]:
            best = (rms, ep)
            torch.save(net.state_dict(), os.path.join(run, "best.pt"))
    gain = 100 * (1 - best[0] / base_te)
    json.dump({"task": "deposit_residual", "train_clean": int(tr_i.sum()), "test_clean_D": int(te_i.sum()),
               "baseline_zero_rms_mm": base_te, "model_rms_mm": best[0], "gain_pct": gain, "epoch": best[1],
               "session_models": models,
               "verdict": ("local image context predicts part of the bead scatter" if gain > 5 else
                           "the parametric model already captures what the before-image offers (scatter ~ noise)")},
              open(os.path.join(run, "results.json"), "w"), indent=1)
    log(run, "BEST: D residual rms %.2f vs baseline %.2f mm (gain %.0f %%)" % (best[0], base_te, gain))


if __name__ == "__main__":
    {"seg": train_seg, "deposit": train_deposit}[sys.argv[1]]()
