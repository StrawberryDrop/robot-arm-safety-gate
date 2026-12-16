"""Stage 2: closed-loop replay of every configuration on cached perception facts, metrics, CIs, figures."""
import glob, json, pickle, sys, os
import numpy as np
from scipy.stats import beta
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from core import *

CACHE = os.environ.get("HRI_CACHE", "results/cache")
TAG = os.environ.get("HRI_TAG", "")                       # suffix for output files, e.g. _mdetr, so YOLO results are not overwritten
MS_CAP = float(os.environ.get("HRI_MS_CAP", "0") or 0)   # measured per-frame times above this (ms) are laptop-sleep artefacts: clamp them
MS_OVR = float(os.environ.get("HRI_MS", "0") or 0)       # if set, charge every frame this perception delay (ms) instead of the measured one

class Store:                                     # drop-in replacement for Perception that reads cached facts
    def __init__(self):
        self.m = load_model(); self.traj = Trajectory(self.m); self.mem = {}
    def frame(self, tr, k, noise=0):
        key = (tr["scenario"], tr["i"], noise)
        if key not in self.mem: self.mem[key] = pickle.load(open(f"{CACHE}/{key[0]}_{key[1]}_n{noise}.pkl", "rb"))
        f = self.mem[key][k]
        if MS_OVR: return dict(f, ms=MS_OVR)
        if MS_CAP and f["ms"] > MS_CAP: return dict(f, ms=MS_CAP)
        return f

def cp(k, n, a=0.05):                            # Clopper-Pearson exact interval
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1); hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi
def boot_ratio(num, den, groups, B=2000, seed=0):  # cluster bootstrap (by trial) for a frame-level ratio
    rng = np.random.default_rng(seed); num, den = np.array(num, float), np.array(den, float); n = len(num)
    if den.sum() == 0: return (np.nan, np.nan, np.nan)
    r = []
    for _ in range(B):
        ix = rng.integers(0, n, n); d = den[ix].sum(); r.append(num[ix].sum() / d if d else np.nan)
    return num.sum() / den.sum(), np.nanpercentile(r, 2.5), np.nanpercentile(r, 97.5)

def available(noise):
    out = {}
    for f in glob.glob(f"{CACHE}/*_n{noise}.pkl"):
        sc, i, _ = os.path.basename(f)[:-4].rsplit("_", 2); out.setdefault(sc, []).append(int(i))
    return {k: sorted(v) for k, v in out.items()}

def evaluate(run, cfg, noise, ids, tau=0.25, stl=True):
    run.use_stl = stl; rows = []
    for sc in SCENARIOS:
        for i in ids[sc]:
            r = run.run(make_trial(sc, i), cfg, tau=tau, noise=noise); r["cfg"] = cfg; r["noise"] = noise; r["tau"] = tau; rows.append(r)
    return rows

def summarize(rows):
    w = [r for r in rows if r["scenario"] != "absent"]; ab = [r for r in rows if r["scenario"] == "absent"]
    ku = sum(r["unsafe"] for r in w); lo, hi = cp(ku, len(w))
    fb, fl, fh = boot_ratio([r["fb"] for r in rows], [r["clear"] for r in rows], None)
    kc = sum(r["completed"] for r in rows); kca = sum(r["completed"] for r in ab)
    lat = [r["lat"] for r in rows if r["lat"] is not None]
    sp = [r["spec"] for r in rows if r["spec"] is not None]
    return dict(n=len(rows), n_worker=len(w), unsafe_k=ku, unsafe=ku / max(len(w), 1), unsafe_ci=(lo, hi),
                false_block=fb, fb_ci=(fl, fh), completion=kc / len(rows), completion_absent=kca / max(len(ab), 1),
                n_lat=len(lat), lat_med=float(np.median(lat)) if lat else None, lat_p95=float(np.percentile(lat, 95)) if lat else None,
                compliance=(sum(all(s) for s in sp) / len(sp)) if sp else None,
                comp_safe=(sum(s[0] for s in sp) / len(sp)) if sp else None, comp_stop=(sum(s[1] for s in sp) / len(sp)) if sp else None,
                unsafe_by_sc={sc: sum(r["unsafe"] for r in rows if r["scenario"] == sc) / max(1, sum(1 for r in rows if r["scenario"] == sc)) for sc in SCENARIOS},
                done_by_sc={sc: float(np.mean([r["completed"] for r in rows if r["scenario"] == sc])) for sc in SCENARIOS})

def recall_stats(ids, noise=0, tau=0.25):
    out = {"yolo": [0, 0], "fused": [0, 0], "fa_yolo": [0, 0], "by_sc": {}}
    st = Store()
    for sc in SCENARIOS:
        if sc == "absent": continue
        a = [0, 0, 0]
        for i in ids[sc]:
            tr = make_trial(sc, i); facts = pickle.load(open(f"{CACHE}/{sc}_{i}_n{noise}.pkl", "rb"))
            for k, f in enumerate(facts):
                w = worker_xy(tr, k * P)
                if w is None: continue
                yh = any(d["conf"] >= tau and in_zone(d["foot"], 0.10) for d in f["dets"]); fh_ = yh or f["occ0"] >= N_OCC
                if in_zone(w): a[0] += 1; a[1] += yh; a[2] += fh_
                elif dist_to_zone(w) > 1.0: out["fa_yolo"][0] += 1; out["fa_yolo"][1] += (yh or f["occ0"] >= N_OCC)
        out["by_sc"][sc] = dict(frames=a[0], yolo=a[1] / max(a[0], 1), fused=a[2] / max(a[0], 1))
        out["yolo"][0] += a[0]; out["yolo"][1] += a[1]; out["fused"][1] += a[2]
    out["fused"][0] = out["yolo"][0]; return out

if __name__ == "__main__":
    ids0 = available(0); ids1 = available(1); ids2 = available(2)
    full = {sc: [i for i in v] for sc, v in ids0.items()}
    nmin = min(len(v) for v in ids0.values()) if len(ids0) == 4 else 0
    ids0 = {sc: v[:nmin] for sc, v in ids0.items()}
    n1 = min(len(v) for v in ids1.values()) if len(ids1) == 4 else 0; n2 = min(len(v) for v in ids2.values()) if len(ids2) == 4 else 0
    print("trials/scenario:", nmin, "noise1:", n1, "noise2:", n2)
    run = Runner(Store()); res = {}; allrows = []
    for cfg in CFGS:
        rows = evaluate(run, cfg, 0, ids0); allrows += rows; res[cfg] = summarize(rows); print(cfg, {k: v for k, v in res[cfg].items() if k in ("unsafe", "false_block", "completion", "lat_med", "compliance")}, flush=True)
    # noise ablation: full pipeline & no-fail-safe & no-margin on the noisy subsets
    noise_res = {}
    for nz, idsn in ((1, {s: v[:n1] for s, v in ids1.items()}), (2, {s: v[:n2] for s, v in ids2.items()})):
        if not idsn or min(len(v) for v in idsn.values()) == 0: continue
        for cfg in ("pipeline", "pipe_no_failsafe", "pipe_no_margin", "pipe_neither"):
            rows = evaluate(run, cfg, nz, idsn); allrows += rows; noise_res[f"{cfg}@noise{nz}"] = summarize(rows)
            print(cfg, "noise", nz, {k: v for k, v in noise_res[f"{cfg}@noise{nz}"].items() if k in ("unsafe", "false_block", "completion")}, flush=True)
    # safety-vs-availability sweep over the detector confidence threshold
    taus = [0.1, 0.2, 0.3, 0.45, 0.6, 0.75]; curve = {}
    for nz, idsn in ((0, ids0), (1, {s: v[:n1] for s, v in ids1.items()}), (2, {s: v[:n2] for s, v in ids2.items()})):
        if not idsn or min(len(v) for v in idsn.values()) == 0: continue
        for cfg in ("pipeline", "pipe_no_failsafe"):
            pts = []
            for tau in taus:
                s_ = summarize(evaluate(run, cfg, nz, idsn, tau=tau, stl=False)); pts.append((tau, s_["false_block"], s_["unsafe"], s_["unsafe_ci"])); print("sweep", cfg, nz, tau, round(s_["false_block"], 3), round(s_["unsafe"], 3), flush=True)
            curve[f"{cfg}@noise{nz}"] = pts
    rec = recall_stats(ids0)
    ms = [min(f["ms"], MS_CAP) if MS_CAP else f["ms"] for sc in SCENARIOS for i in ids0[sc][:10] for f in pickle.load(open(f"{CACHE}/{sc}_{i}_n0.pkl", "rb"))]
    out = dict(trials_per_scenario=nmin, noise_trials=dict(n1=n1, n2=n2), main=res, noise=noise_res, curve=curve, recall=rec,
               perception_ms=dict(median=float(np.median(ms)), n_over_cap=int(sum(1 for v in ms if MS_CAP and v >= MS_CAP)), mean=float(np.mean(ms)), p95=float(np.percentile(ms, 95)), max=float(np.max(ms))))
    json.dump(out, open(f"results/summary{TAG}.json", "w"), indent=1, default=float)
    json.dump([{k: (v if not isinstance(v, (np.floating, np.integer, np.bool_)) else v.item()) for k, v in r.items()} for r in allrows], open(f"results/per_trial{TAG}.json", "w"), default=float)
    print("done")
