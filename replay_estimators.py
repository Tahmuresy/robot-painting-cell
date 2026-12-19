"""replay_estimators.py -- which online deposit-offset estimator would have done best on placement A?

Each visible curve i of block b measures the TRUE offset along its left normal n_i:
    z_i = cross_i + n_i . c_used_b       (= n_i . c_true + noise)     -- independent of the policy
so any estimator can be replayed on the real data: before block b it commits to c_b, and its error on
block b is e_i = z_i - n_i . c_b (forward-chained: c_b uses blocks < b only).

Estimators: E0 none (prior); E1 EWMA(0.6) per block with the guard (as run); E2 Kalman random walk with
scalar per-curve updates (no guard needed); E3 Kalman constant velocity (offset + drift per block).
Kalman process noise is tuned on blocks 1-40 (train) and evaluated on 41-86 (test); EWMA is not tuned.
"""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.argv = sys.argv[:1]
import run_placement as R                     # noqa: E402

pc = R.Placement("A")
prior = np.array(pc.plan["summary"]["correction_prior"]["c"])
blocks = sorted(int(k) for k, v in pc.prog["blocks"].items() if v.get("status") == "verified")
data = {}
for b in blocks:
    bk = pc.prog["blocks"][str(b)]
    cu = np.array(bk.get("c_used", prior))
    N, z = [], []
    for r in bk["rows"]:
        if r["status"] != "painted" or r["cross_mm"] is None:
            continue
        t = pc.tpoly(r["id"])
        d = t[-1] - t[0]
        L = np.linalg.norm(d)
        if L < 8:
            continue
        d /= L
        n = np.array([-d[1], d[0]])
        N.append(n)
        z.append(r["cross_mm"] + n @ cu)
    data[b] = (np.array(N).reshape(-1, 2), np.array(z))
SIG = 1.2      # per-curve measurement noise (mm): the within-block residual after the offset fit (A: ~1.1-1.6)


def run(policy, q_c=0.0, q_v=0.0, lam=0.6):
    errs = {}
    if policy in ("kf_rw", "kf_cv"):
        nx = 2 if policy == "kf_rw" else 4
        x = np.r_[prior, np.zeros(nx - 2)]
        P = np.diag([4.0, 4.0] + ([0.05, 0.05] if nx == 4 else []))
        F = np.eye(nx)
        if nx == 4:
            F[0, 2] = F[1, 3] = 1.0
        Q = np.diag([q_c, q_c] + ([q_v, q_v] if nx == 4 else []))
    c = prior.copy()
    for b in blocks:
        N, z = data[b]
        if policy in ("kf_rw", "kf_cv"):
            x = F @ x
            P = F @ P @ F.T + Q
            c = x[:2].copy()
        if len(z):
            errs[b] = z - N @ c                            # error with the correction committed before block b
        if policy == "ewma":
            if len(z) >= 10 and np.sqrt(np.linalg.cond(N.T @ N)) <= 6:
                d, *_ = np.linalg.lstsq(N, z - N @ c, rcond=None)
                c = c + lam * d
        elif policy in ("kf_rw", "kf_cv"):
            for n, zi in zip(N, z):
                H = np.r_[n, np.zeros(len(x) - 2)]
                S_ = H @ P @ H + SIG ** 2
                K = P @ H / S_
                x = x + K * (zi - H @ x)
                P = P - np.outer(K, H @ P)
    return errs


def rms(errs, lo, hi):
    e = np.concatenate([v for b, v in errs.items() if lo <= b <= hi] or [np.zeros(0)])
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else None


res = {"E0_none": run("none"), "E1_ewma_guard": run("ewma")}
best = {}
for pol, grid in (("kf_rw", [(qc, 0.0) for qc in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)]),
                  ("kf_cv", [(qc, qv) for qc in (0.005, 0.02, 0.05, 0.1) for qv in (1e-5, 1e-4, 1e-3)])):
    scores = [(rms(run(pol, *g), 2, 40), g) for g in grid]
    s, g = min(scores)
    best[pol] = dict(q=g, train_rms=s)
    res["E2_kalman_rw" if pol == "kf_rw" else "E3_kalman_cv"] = run(pol, *g)
out = {k: dict(train_2_40=rms(v, 2, 40), test_41_86=rms(v, 41, 86), all_2_86=rms(v, 2, 86),
               test_blocks_with_data=sum(1 for b in v if b >= 41)) for k, v in res.items()}
out["_tuning"] = best
json.dump(out, open(os.path.join(pc.dir, "replay_estimators.json"), "w"), indent=1)
for k, v in out.items():
    if not k.startswith("_"):
        print("%-16s train(2-40) %.3f  TEST(41-86) %.3f  all %.3f mm" % (k, v["train_2_40"], v["test_41_86"], v["all_2_86"]))
print("tuning (train only):", best)
