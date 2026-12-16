import os, json
os.environ.setdefault("HRI_DETECTOR", "dummy")
import core, stage2_analyze as S
run = core.Runner(S.Store()); ids = S.available(0); out = {}
def go(cfg, tag):
    s = S.summarize(S.evaluate(run, cfg, 0, ids)); out[tag] = {k: s[k] for k in ("n", "n_worker", "unsafe_k", "unsafe_ci", "false_block", "fb_ci", "completion", "completion_absent", "compliance", "unsafe_by_sc", "lat_med")}
    print(f"{tag:20s} unsafe {s['unsafe_k']:3d}/{s['n_worker']} CI [{s['unsafe_ci'][0]:.3f},{s['unsafe_ci'][1]:.3f}]  false-block {100*s['false_block']:5.1f}%  completion {100*s['completion']:5.1f}%  STL {s['compliance']}", flush=True)
for cfg in ("mllm_only", "geometry_only", "oracle_monitor", "pipeline", "pipe_no_failsafe", "pipe_no_margin", "pipe_neither", "pipe_cv", "pipe_pf", "pipe_pfr", "pipe_cv_nofs", "pipe_pf_nofs", "pipe_pfr_nofs", "pipe_ssm", "oracle_ssm", "oracle_ttc", "oracle_field"): go(cfg, cfg)
for th in (1.0, 1.5, 2.0, 3.0): core.TTC_THR = th; go("pipe_ttc", f"pipe_ttc_{th}")
for th in (1.5, 2.0, 3.0, 5.0): core.FIELD_TH = th; go("pipe_field", f"pipe_field_{th}")
json.dump(out, open("results/base4_published_74ms.json", "w"), indent=1, default=float)
