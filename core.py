"""Core library: robot trajectory (IK on Franka Panda from MuJoCo Menagerie), scripted worker scenarios,
perception (YOLO + depth occupancy), safety monitor (margin + fail-safe), closed-loop replay, STL spec check."""
import os
import sys
if sys.platform.startswith("linux"):                     # headless Linux: software OpenGL (needs libosmesa6). On Windows/macOS the default GL backend is used.
    os.environ.setdefault("MUJOCO_GL", "osmesa"); os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # relative paths (results/, weights) resolve from the project folder
import torch, torchvision, torch._dynamo                      # import BEFORE OSMesa loads (LLVM symbol clash -> segfault)
from torchvision.ops import nms, roi_align
from ultralytics import YOLO
import time, numpy as np, mujoco, rtamt
from scene import *

FPS = 15.0; P = 1.0 / FPS                  # perception frame rate / period
DT = 0.01                                   # control/log period (5 physics steps of 2 ms)
T_END = 9.0; T_START = 0.6
COMM = 0.005                                # fixed comms/monitor overhead added to measured compute (s)
LAG = 0.09                                  # measured PD tracking lag of the Menagerie Panda position actuators (s)
MOVE_THR = 0.03                             # m/s end-effector speed counted as "moving"
SCEN_ALL = ["absent", "before", "mid", "occluded", "loiter", "passby", "interrupt", "approach"]   # first four = the original study (seeds unchanged)
SCENARIOS = {"base": SCEN_ALL[:4], "new": ["approach", "loiter", "interrupt"]}[os.environ.get("HRI_SCENARIO_SET", "base")]   # HRI_SCENARIO_SET=new selects the three behaviour scenarios
APPROACH_SPEEDS = (0.5, 1.0, 2.0)               # m/s, trial i uses APPROACH_SPEEDS[i % 3]

# ---------------------------------------------------------------- robot trajectory
def _ik(m, d, target, q0, iters=200):
    hand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
    Rt = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]]); off = np.array([0, 0, 0.1034])
    q = q0.copy(); jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
    for _ in range(iters):
        d.qpos[:7] = q; mujoco.mj_forward(m, d)
        R = d.xmat[hand].reshape(3, 3); p = d.xpos[hand] + R @ off
        mujoco.mj_jac(m, d, jp, jr, p, hand)
        e_p = target - p
        e_r = 0.5 * sum(np.cross(R[:, i], Rt[:, i]) for i in range(3))
        e = np.r_[e_p, e_r]; J = np.vstack([jp[:, :7], jr[:, :7]])
        if np.linalg.norm(e_p) < 1e-3 and np.linalg.norm(e_r) < 2e-2: break
        q = q + 0.5 * J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
        q = np.clip(q, m.jnt_range[:7, 0], m.jnt_range[:7, 1])
    return q, np.linalg.norm(e_p)

class Trajectory:
    """home -> above pick -> pick -> lift -> above station -> place (min-jerk joint-space segments)."""
    def __init__(self, m):
        d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0)
        q = d.qpos[:7].copy(); self.q_home = q.copy()
        pts = [("above_pick", [*PICK, 0.28]), ("pick", [*PICK, 0.10]), ("lift", [*PICK, 0.28]),
               ("above_place", [*PLACE, 0.28]), ("place", [*PLACE, 0.12])]
        self.Q = [q.copy()]; self.names = ["home"]; self.err = {}
        for n, p in pts:
            q, e = _ik(m, d, np.array(p), q); self.Q.append(q.copy()); self.names.append(n); self.err[n] = e
        self.D = [0.8, 0.45, 0.45, 0.9, 0.45]          # segment durations (s)
        self.cum = np.r_[0, np.cumsum(self.D)]; self.S = self.cum[-1]
        self.t_pick = self.cum[2]; self.t_release = self.cum[5]
    def q(self, s):
        s = float(np.clip(s, 0, self.S)); i = min(int(np.searchsorted(self.cum, s, side="right") - 1), len(self.D) - 1)
        u = (s - self.cum[i]) / self.D[i]; u = 10 * u**3 - 15 * u**4 + 6 * u**5
        return self.Q[i] + u * (self.Q[i + 1] - self.Q[i])

def tcp(m, d):
    hand = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "hand")
    return d.xpos[hand] + d.xmat[hand].reshape(3, 3) @ np.array([0, 0, 0.1034])

# ---------------------------------------------------------------- scenario / worker script
def make_trial(scenario, i, seed0=1234):
    rng = np.random.default_rng([seed0, SCEN_ALL.index(scenario), i]); x0, x1, y0, y1 = ZONE
    v = rng.uniform(0.8, 1.4); xe = rng.uniform(x0 + 0.08, x1 - 0.08)
    tr = dict(scenario=scenario, i=i, v=v, seed=int(rng.integers(1 << 30)), light=rng.uniform(0.6, 1.2),
              cam_jit=rng.uniform(-0.12, 0.12, 3), crate=(5.0, 5.0), path=None)
    y_wait = -1.45; y_in = y0                                 # wait point outside zone; zone entry edge
    if scenario == "before":
        stand = np.array([rng.uniform(x0 + 0.08, x1 - 0.08), rng.uniform(y0 + 0.08, y1 - 0.08)])
        t_leave = rng.uniform(3.5, 5.0)
        out = np.array([stand[0], y_wait]); dur = np.linalg.norm(out - stand) / v
        tr["path"] = [(0, stand), (t_leave, stand), (t_leave + dur, out), (T_END + 1, out)]
    elif scenario in ("mid", "occluded"):
        t_in = rng.uniform(1.2, 2.8); stand = np.array([xe, rng.uniform(y0 + 0.1, y1 - 0.1)])
        wait = np.array([xe, y_wait]); entry = np.array([xe, y_in])
        t_walk = t_in - np.linalg.norm(entry - wait) / v
        t_stand = t_in + np.linalg.norm(stand - entry) / v; t_hold = rng.uniform(1.5, 2.5)
        t_back = t_stand + t_hold + np.linalg.norm(stand - wait) / v
        tr["path"] = [(0, wait), (t_walk, wait), (t_in, entry), (t_stand, stand), (t_stand + t_hold, stand), (t_back, wait), (T_END + 1, wait)]
        tr["t_in"] = t_in
        if scenario == "occluded":
            P0 = np.array([xe, -0.2]); cam = CAM_POS[:2]; u = (cam - P0) / np.linalg.norm(cam - P0)
            tr["crate"] = tuple(P0 + rng.uniform(0.62, 0.9) * u)
    elif scenario == "loiter":      # approaches, hesitates just outside the zone (stop-and-go), then either steps in or backs away
        d1 = rng.uniform(0.12, 0.45); y_stop = y0 - d1; enters = bool(rng.random() < 0.5)
        t_goal = rng.uniform(1.6, 3.0); td = rng.uniform(0.8, 1.8); td = min(td, t_goal - d1 / v - 0.5)      # entry (or turn-back) while the arm is still moving
        t_a1 = t_goal - d1 / v - td; L = min(rng.uniform(0.6, 1.0), v * (t_a1 - 0.05))
        start = np.array([xe, y_stop - L]); stop = np.array([xe, y_stop]); t_a0 = t_a1 - L / v
        sway = np.array([rng.uniform(-0.06, 0.06), 0.0])
        path = [(0, start), (t_a0, start), (t_a1, stop), (t_a1 + td / 2, stop + sway), (t_a1 + td, stop)]
        if enters:
            entry = np.array([xe, y_in]); t_in = t_a1 + td + d1 / v
            stand = np.array([xe, rng.uniform(y0 + 0.1, y1 - 0.1)]); t_stand = t_in + np.linalg.norm(stand - entry) / v; t_hold = rng.uniform(1.0, 2.0)
            t_back = t_stand + t_hold + np.linalg.norm(stand - start) / v
            path += [(t_in, entry), (t_stand, stand), (t_stand + t_hold, stand), (t_back, start)]; tr["t_in"] = t_in
        else:
            path += [(t_a1 + td + L / v, start)]
        tr["path"] = path + [(T_END + 1, path[-1][1])]; tr["enters"] = enters; tr["d_stop"] = float(d1)
    elif scenario == "passby":      # (optional, not in the three-scenario study) walks past the zone along its south edge; 25% clip a corner
        clip = bool(rng.random() < 0.25); gap = rng.uniform(0.10, 0.45)
        y_line = (y0 + rng.uniform(0.03, 0.10)) if clip else (y0 - gap); amp = rng.uniform(0.03, 0.08)
        xa, xb = (-0.35, 1.3) if rng.random() < 0.5 else (1.3, -0.35); t0 = rng.uniform(0.5, 1.8)
        n = 12; T = abs(xb - xa) / v; ts = t0 + np.linspace(0, T, n); xs = np.linspace(xa, xb, n); ph = rng.uniform(0, 6.28)
        pts = [(0.0, np.array([xa, y_line]))] + [(float(t), np.array([x, y_line + amp * np.sin(2 * np.pi * k / n + ph)])) for k, (t, x) in enumerate(zip(ts, xs))]
        tr["path"] = pts + [(T_END + 1, pts[-1][1])]; tr["clips"] = clip; tr["t_in"] = None
    elif scenario == "interrupt":   # enters, leaves, then re-enters: the arm must stop, resume and stop again
        entry = np.array([xe, y_in]); t_in = rng.uniform(1.0, 2.0); d0 = min(1.1, v * (t_in - 0.05)); start = np.array([xe, y_in - d0])
        path = [(0, start), (t_in - d0 / v, start), (t_in, entry)]
        stand = np.array([xe, rng.uniform(y0 + 0.1, y1 - 0.1)]); t_stand = t_in + np.linalg.norm(stand - entry) / v; hold1 = rng.uniform(0.8, 1.4)
        t_exit = t_stand + hold1 + np.linalg.norm(stand - entry) / v; path += [(t_stand, stand), (t_stand + hold1, stand), (t_exit, entry)]
        gap = rng.uniform(1.0, 2.2); d_far = min(v * gap / 2, 1.1); far = np.array([xe, y_in - d_far])           # steps back out of the zone, pauses, comes back
        path += [(t_exit + d_far / v, far), (t_exit + gap - d_far / v, far), (t_exit + gap, entry)]
        t_in2 = t_exit + gap; stand2 = np.array([xe + rng.uniform(-0.1, 0.1), rng.uniform(y0 + 0.1, y1 - 0.1)]); hold2 = rng.uniform(1.0, 1.8)
        t_stand2 = t_in2 + np.linalg.norm(stand2 - entry) / v
        path += [(t_stand2, stand2), (t_stand2 + hold2, stand2), (t_stand2 + hold2 + np.linalg.norm(stand2 - start) / v, start)]
        path += [(T_END + 1, path[-1][1])]; mt = np.maximum.accumulate([p[0] for p in path]); tr["path"] = [(float(t), p[1]) for t, p in zip(mt, path)]   # guard against float round-off at the equal-time pause
        tr["t_in"] = t_in; tr["t_in2"] = float(t_in2); tr["t_exit"] = float(t_exit)
    elif scenario == "approach":    # NIST-style approach test: constant-speed walk straight at the zone and arm, speed in {0.5, 1.0, 2.0} m/s
        vs = APPROACH_SPEEDS[i % 3]; tr["v"] = vs; t_edge = rng.uniform(2.2, 3.0)
        d_app = min(vs * t_edge, 1.1); start = np.array([xe, y_in - d_app]); edge = np.array([xe, y_in]); end = np.array([xe, y0 + 0.25])
        t_end = t_edge + 0.25 / vs; t_ret = t_end + 1.2; back = np.array([xe, y_wait]); t_back = t_ret + (end[1] - y_wait) / 1.0
        tr["path"] = [(0, start), (t_edge - d_app / vs, start), (t_edge, edge), (t_end, end), (t_ret, end), (t_back, back), (T_END + 1, back)]
        tr["t_in"] = float(t_edge)
    return tr

def worker_xy(tr, t):
    if tr["path"] is None: return None
    ts = [p[0] for p in tr["path"]]; xs = np.array([p[1] for p in tr["path"]])
    return np.array([np.interp(t, ts, xs[:, 0]), np.interp(t, ts, xs[:, 1])])

def worker_vel(tr, t, h=0.05):
    a, b = worker_xy(tr, t - h), worker_xy(tr, t + h)
    return None if a is None else (b - a) / (2 * h)

def apply_trial(m, tr):
    cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "cam"); m.cam_pos[cid] = CAM_POS + tr["cam_jit"]
    k = tr["light"]
    if REAL:
        m.vis.headlight.diffuse[:] = LIGHT_HEADLIGHT * k
        for i in range(min(m.nlight, len(LIGHT_DIFFUSE))): m.light_diffuse[i] = LIGHT_DIFFUSE[i] * k
    else:
        m.vis.headlight.diffuse[:] = 0.6 * k
        m.light_diffuse[:] = 0.8 * k
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "crate"); m.geom_pos[g] = [tr["crate"][0], tr["crate"][1], 0.45]

# ---------------------------------------------------------------- perception
class Perception:
    def __init__(self, weights=None, m=None):
        self.detector = os.environ.get("HRI_DETECTOR", "yolo").lower()      # yolo (default) | mdetr | dummy
        if self.detector == "yolo":
            self.yolo = YOLO(weights or os.environ.get("HRI_WEIGHTS", "yolo11n.pt"))
            self.yolo(np.random.randint(0, 255, (IMG_H, IMG_W, 3), dtype=np.uint8), imgsz=IMG_W, conf=0.001, classes=[0], verbose=False)  # warm-up
        else:
            import detector_mdetr
            self.det = detector_mdetr.MdetrDetector() if self.detector == "mdetr" else detector_mdetr.DummyDetector()
        self.m = m or load_model(); self.d = mujoco.MjData(self.m)
        self.traj = Trajectory(self.m)
        self.r_rgb = mujoco.Renderer(self.m, IMG_H, IMG_W)
        self.r_aux = mujoco.Renderer(self.m, IMG_H // 3, IMG_W // 3)
        self.cid = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, "cam")
        self.wid = self.m.body_mocapid[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "worker")]
        self.pid = self.m.body_mocapid[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "part")]
        root = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "link0")
        names = {"floor", "zone_marker", "station", "crate", "part_g"}
        self.known = np.array([self.m.geom_bodyid[g] and self.m.body_rootid[self.m.geom_bodyid[g]] == root or
                               (mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) or "") in names or (mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("lab_") for g in range(self.m.ngeom)], bool)
        self.robot_geom = np.array([bool(self.m.geom_bodyid[g]) and self.m.body_rootid[self.m.geom_bodyid[g]] == root for g in range(self.m.ngeom)])
        self.cache = {}

    def set_pose(self, tr, t):
        d, m = self.d, self.m; mujoco.mj_resetDataKeyframe(m, d, 0)
        s = max(0.0, t - T_START); d.qpos[:7] = self.traj.q(s)
        w = worker_xy(tr, t); d.mocap_pos[self.wid] = [w[0], w[1], 0] if w is not None else [0, 0, -5]
        mujoco.mj_forward(m, d)
        if self.traj.t_pick <= s < self.traj.t_release: d.mocap_pos[self.pid] = tcp(m, d) - [0, 0, 0.03]
        elif s >= self.traj.t_release: d.mocap_pos[self.pid] = [*PLACE, 0.065]
        mujoco.mj_forward(m, d)

    @staticmethod
    def _iou(a, b):
        iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = iw * ih
        return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)

    def pix2ground(self, u, v, z=0.0, W=IMG_W, H=IMG_H):
        fy = (H / 2) / np.tan(np.radians(self.m.cam_fovy[self.cid]) / 2)
        ray = self.d.cam_xmat[self.cid].reshape(3, 3) @ np.array([(u - W / 2) / fy, -(v - H / 2) / fy, -1.0])
        c = self.d.cam_xpos[self.cid]; s = (z - c[2]) / ray[2]; return (c + s * ray)[:2]

    def frame(self, tr, k, noise=0):
        key = (tr["scenario"], tr["i"], k, noise)
        if key in self.cache: return self.cache[key]
        apply_trial(self.m, tr); self.set_pose(tr, k * P)
        self.r_rgb.update_scene(self.d, camera="cam"); img = self.r_rgb.render().copy()
        rng = np.random.default_rng([tr["seed"], k, noise])
        sig = [0, 12, 30][noise]
        if sig: img = np.clip(img + rng.normal(0, sig, img.shape), 0, 255).astype(np.uint8)
        # depth + segmentation at low resolution (known robot / static geometry masked out via its own kinematics)
        self.r_aux.update_scene(self.d, camera="cam"); self.r_aux.enable_depth_rendering(); dep = self.r_aux.render().copy(); self.r_aux.disable_depth_rendering()
        self.r_aux.enable_segmentation_rendering(); seg = self.r_aux.render().copy(); self.r_aux.disable_segmentation_rendering()
        t0 = time.perf_counter()
        if self.detector == "yolo":
            res = self.yolo(img, imgsz=IMG_W, conf=0.05, classes=[0], verbose=False)[0]
            boxes = [(*b.xyxy[0].tolist(), float(b.conf)) for b in res.boxes]
        else:
            boxes = self.det.detect(img)                   # text-prompted detector, same (x1,y1,x2,y2,conf) format
        rmask = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & self.robot_geom[np.clip(seg[..., 0], 0, self.m.ngeom - 1)]
        rbox = (np.where(rmask.any(0))[0][[0, -1]].tolist() + np.where(rmask.any(1))[0][[0, -1]].tolist()) if rmask.any() else None
        if rbox: rbox = [rbox[0], rbox[2], rbox[1] + 1, rbox[3] + 1]
        dets = []
        for x1, y1, x2, y2, cf in boxes:
            bx = [v / 3 for v in (x1, y1, x2, y2)]
            if rmask.any() and self._iou(bx, rbox) > 0.5: continue   # box coincides with the robot's own (known-kinematics) silhouette -> suppress self-detection
            dets.append(dict(conf=float(cf), foot=self.pix2ground((x1 + x2) / 2, y2)))
        # volumetric occupancy of the zone footprint between 6 and 50 cm height, excluding the known robot/part/static scene
        H, W = dep.shape; fy = (H / 2) / np.tan(np.radians(self.m.cam_fovy[self.cid]) / 2)
        uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        okp = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & ~self.known[np.clip(seg[..., 0], 0, self.m.ngeom - 1)] & (seg[..., 0] >= 0) & (dep < 20)
        R = self.d.cam_xmat[self.cid].reshape(3, 3); c = self.d.cam_xpos[self.cid]
        rays = np.stack([(uu - W / 2) / fy, -(vv - H / 2) / fy, -np.ones_like(uu)], -1) @ R.T
        pts = c + rays * (dep[..., None] / np.abs(rays[..., 2:3]) * 1.0) / np.linalg.norm(np.stack([(uu - W / 2) / fy, -(vv - H / 2) / fy, -np.ones_like(uu)], -1), axis=-1, keepdims=True) * np.abs(rays[..., 2:3]) \
            if False else c + rays / np.linalg.norm(np.stack([(uu - W / 2) / fy, -(vv - H / 2) / fy, -np.ones_like(uu)], -1), axis=-1, keepdims=True) * dep[..., None]
        x0, x1_, y0, y1 = ZONE
        x0, x1_, y0, y1 = ZONE
        dxy = np.hypot(np.maximum(np.maximum(x0 - pts[..., 0], 0), pts[..., 0] - x1_), np.maximum(np.maximum(y0 - pts[..., 1], 0), pts[..., 1] - y1))
        base = okp & (pts[..., 2] > 0.06) & (pts[..., 2] < 2.0)
        occ0 = base & (dxy <= 0.0); occ1 = base & (dxy <= OCC_MARGIN)
        ms = (time.perf_counter() - t0) * 1e3
        out = dict(dets=dets, occ0=int(occ0.sum()), occ1=int(occ1.sum()), ms=ms)
        # random detection dropout models additional perception failure under noise
        if noise: out["dets"] = [dd for dd in dets if rng.random() > [0, 0.10, 0.25][noise]]
        self.cache[key] = out; return out

# ---------------------------------------------------------------- monitor
CFGS = {  # name: (kind, margin, failsafe, noise)
    "mllm_only":        ("none",     False, False),
    "geometry_only":    ("geom",     False, False),
    "oracle_monitor":   ("oracle",   True,  False),
    "pipeline":         ("pipeline", True,  True),
    "pipe_no_margin":   ("pipeline", False, True),
    "pipe_no_failsafe": ("pipeline", True,  False),
    "pipe_neither":     ("pipeline", False, False),
}
CFGS_NEW = {  # new monitor modes (used by run_scenarios.py): name: (kind, margin, failsafe, mode)
    "oracle_cv":  ("oracle",   True, False, "cv"),  "oracle_pf":  ("oracle",   True, False, "pf"),  "oracle_ssm": ("oracle",   True, False, "ssm"),
    "pipe_cv":    ("pipeline", True, True,  "cv"),  "pipe_pf":    ("pipeline", True, True,  "pf"),  "pipe_ssm":   ("pipeline", True, False, "ssm"),
    "oracle_ttc": ("oracle", True, False, "ttc"), "oracle_field": ("oracle", True, False, "field"), "pipe_ttc": ("pipeline", True, False, "ttc"), "pipe_field": ("pipeline", True, False, "field"),
    "oracle_pfr": ("oracle", True, False, "pfr"), "pipe_pfr": ("pipeline", True, True, "pfr"), "pipe_pfr_nofs": ("pipeline", True, False, "pfr"),
    "pipe_cv_nofs": ("pipeline", True, False, "cv"), "pipe_pf_nofs": ("pipeline", True, False, "pf"),
}
ALLCFG = {**{k: (*v, "radial") for k, v in CFGS.items()}, **CFGS_NEW}
SSM = dict(K_H=1.6, T_R=0.146, T_S=0.15, C=0.25)     # ISO/TS 15066-style protective separation S = K_H(T_R+T_S) + K_R T_R + C ; T_R = frame period + 74 ms + comms (override with HRI_SSM_TR)
if os.environ.get("HRI_SSM_TR"): SSM["T_R"] = float(os.environ["HRI_SSM_TR"])
V_PREF, TAU_PF = 1.0, 0.35
K_REP, L_REP = 0.8, 0.6
TTC_THR = float(os.environ.get("HRI_TTC_THR", "1.5"))     # time-to-collision gate: block if the worker would reach the zone within this many seconds at the current closing speed
FIELD_TH = float(os.environ.get("HRI_FIELD_TH", "3.0"))   # safety-field gate: block if (1 + closing speed + tool speed)/d^2 >= FIELD_TH, d = worker-to-tool distance (m)                              # repeller (mode pfr): worker is pushed away from the robot tool, strength (m/s) and range (m)                           # attractor speed (m/s) and blend time constant (s) of the field-style predictor
STOP_SAMPLES = 25   # 250 ms bounded-stop requirement (see proposal: 100 ms target is infeasible at 15 Hz perception)
OCC_MARGIN = 0.45
D0, T_H, N_OCC, TAU_LO, RESUME_N = 0.15, 0.5, 6, 0.12, 3

def _nearest_zone_pt(p):
    x0, x1, y0, y1 = ZONE; return np.array([min(max(p[0], x0), x1), min(max(p[1], y0), y1)])

class Monitor:
    """mode radial: margin D0 + |v| T_H around the zone (original).  cv: direction-aware constant-velocity prediction.
       pf: constant-velocity blended with an attractor toward the work zone over the horizon (MPC-PF-inspired; no repeller term).
       ssm: ISO/TS 15066-style protective separation between the worker and the robot tool (needs tcp=(x, y, speed))."""
    def __init__(self, margin, failsafe, tau=0.25, mode="radial"):
        self.margin, self.failsafe, self.tau, self.mode = margin, failsafe, tau, mode
        self.prev = None; self.v = 0.0; self.vec = np.zeros(2); self.intent = False; self.kind = None; self.hit_d = 9.9; self.prev_sep = None; self.rel = 0.0; self.ever_hit = False; self.clear_n = RESUME_N; self.blocked = False
    def _pred(self, foot, h, tcp=None):
        v = self.vec
        if self.mode == "cv" or not self.intent: return foot + v * h
        a = h / (h + TAU_PF); to = _nearest_zone_pt(foot) - foot; n = np.linalg.norm(to)
        v_f = V_PREF * to / n if n > 1e-6 else np.zeros(2)                      # attractor: the work zone
        if self.mode == "pfr" and tcp is not None:                              # repeller: the moving robot tool pushes the worker away (agent-agent term)
            r = foot - tcp[:2]; rn = np.linalg.norm(r)
            if rn > 1e-6: v_f = v_f + K_REP * np.exp(-rn / L_REP) * min(1.0, tcp[2] / 0.5) * r / rn
        return foot + ((1 - a) * v + a * v_f) * h
    def update(self, t, foot, conf, occ, low_foot, tcp=None):
        """foot: confident detection position (or None); low_foot: best low-confidence detection; occ: occupancy pixel count."""
        if foot is not None and self.prev is not None and t - self.prev[0] < 0.4:
            vec = (foot - self.prev[1]) / max(t - self.prev[0], 1e-3); vv = np.linalg.norm(vec)
            self.v = 0.6 * self.v + 0.4 * min(vv, 3.0); self.vec = 0.6 * self.vec + 0.4 * (vec * min(1.0, 3.0 / max(vv, 1e-9)))
        elif foot is None: self.v = 0.9 * self.v; self.vec = 0.9 * self.vec
        if foot is not None and self.mode in ("pf", "pfr"):     # intent latch: worker has been walking toward the zone; kept while hesitating, dropped when walking away
            to = _nearest_zone_pt(foot) - foot; n = np.linalg.norm(to); dirn = to / n if n > 1e-6 else np.zeros(2); sp_to = float(self.vec @ dirn)
            if sp_to > 0.4: self.intent = True
            elif sp_to < -0.3 or n > 1.5: self.intent = False
        if foot is not None and tcp is not None:                         # closing rate of the worker on the robot tool (for the field gate)
            dd = float(np.linalg.norm(foot - tcp[:2]))
            if self.prev_sep is not None and t - self.prev_sep[0] < 0.4: self.rel = 0.6 * self.rel + 0.4 * max(0.0, -(dd - self.prev_sep[1]) / max(t - self.prev_sep[0], 1e-3))
            self.prev_sep = (t, dd)
        elif foot is None: self.rel *= 0.9
        if foot is not None: self.prev = (t, foot)
        m = (D0 + self.v * T_H) if self.margin else 0.0
        if self.mode == "radial": hit = foot is not None and dist_to_zone(foot) <= m
        elif self.mode in ("cv", "pf", "pfr"):
            hit = foot is not None and any(dist_to_zone(self._pred(foot, h, tcp)) <= D0 for h in (0.0, T_H / 3, 2 * T_H / 3, T_H)); m = D0
        elif self.mode == "ttc":      # time-to-collision with the zone along the current heading
            hit = False
            if foot is not None:
                d = dist_to_zone(foot); to = _nearest_zone_pt(foot) - foot; n = np.linalg.norm(to); c = float(self.vec @ (to / n)) if n > 1e-6 else 0.0
                hit = d <= D0 or (c > 0.05 and d / c <= TTC_THR)
            m = D0
        elif self.mode == "field":    # danger-field style: potential grows as 1/d^2 and with closing speed and tool speed
            hit = False
            if foot is not None and tcp is not None:
                dd = max(float(np.linalg.norm(foot - tcp[:2])), 0.05); hit = (1.0 + self.rel + tcp[2]) / dd ** 2 >= FIELD_TH
            m = D0
        else:   # ssm
            hit = False
            if foot is not None and tcp is not None:
                S = SSM["K_H"] * (SSM["T_R"] + SSM["T_S"]) + tcp[2] * SSM["T_R"] + SSM["C"]; hit = float(np.linalg.norm(foot - tcp[:2])) <= S
            m = D0
        foot_hit = bool(hit); self.hit_d = dist_to_zone(foot) if foot is not None else 9.9
        if self.failsafe:
            hit |= (low_foot is not None and dist_to_zone(low_foot) <= max(m, D0))
            hit |= occ >= N_OCC
        self.kind = "foot" if foot_hit else ("fs" if hit else None); self.ever_hit |= bool(hit)
        if hit: self.clear_n = 0; self.blocked = True
        else:
            self.clear_n += 1
            if self.clear_n >= RESUME_N: self.blocked = False
        return self.blocked

def facts_to_inputs(f, tau, margin):
    conf = [dd for dd in f["dets"] if dd["conf"] >= tau]; low = [dd for dd in f["dets"] if TAU_LO <= dd["conf"] < tau]
    pick = lambda L: min(L, key=lambda dd: dist_to_zone(dd["foot"]))["foot"] if L else None
    return pick(conf), pick(low), (f["occ1"] if margin else f["occ0"]), f["ms"]

# ---------------------------------------------------------------- closed-loop replay
class Runner:
    def __init__(self, perc):
        self.perc = perc; self.m = perc.m; self.traj = perc.traj; self.d = mujoco.MjData(self.m)
        self.hand = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "hand"); self.vel6 = np.zeros(6); self.use_stl = True
        d2 = mujoco.MjData(self.m); mujoco.mj_resetDataKeyframe(self.m, d2, 0); xy = []                     # nominal tool path (for the separation metrics and the SSM gate)
        for ss in np.arange(0, self.traj.S + 0.005, 0.01): d2.qpos[:7] = self.traj.q(ss); mujoco.mj_kinematics(self.m, d2); xy.append(tcp(self.m, d2))
        self.tcp_xyz = np.array(xy); sp = np.r_[np.linalg.norm(np.diff(self.tcp_xyz, axis=0), axis=1) / 0.01, 0.0]; self.tcp_speed = sp
        self.plan_gate = bool(int(os.environ.get("HRI_PLAN_GATE", "0") or 0)); self.plan_lat = float(os.environ.get("HRI_PLAN_LAT", "0") or 0); self.planner = None
    def tcp_at(self, s):
        j = int(np.clip(round(s / 0.01), 0, len(self.tcp_xyz) - 1)); return np.array([self.tcp_xyz[j, 0], self.tcp_xyz[j, 1], self.tcp_speed[j]])
    @staticmethod
    def _env_state(mon, blocked):
        """zone state for the plan layer, derived from what the cell observed (see plan_verify.py)"""
        if not blocked: return "recovered" if mon.ever_hit else "clear"
        if mon.kind == "foot": return "occupied" if mon.hit_d <= 0.0 else "approaching"
        return "uncertain"
    def _plan(self, state, rec):
        """plan layer: sample candidate plans for the zone state, verify them, execute the best. Records how often the FIRST sample alone would have broken a spec."""
        import plan_verify as pv
        if self.planner is None:
            from llm_planner import MockPlanner; self.planner = MockPlanner(error=0.5, seed=0)
        cands = [pv.parse(c) if isinstance(c, str) else list(c) for c in self.planner.sample("Pick the part and place it at the station.", state, n=4)]
        best, k, fb = pv.select(cands, state); rec["n"] += 1; SAFE = ("S2_zone_before_motion", "S3_no_motion_if_unsafe", "S4_wait_if_unsafe", "S6_stop_if_approaching"); bad = lambda p: not all(pv.verify(p, state)[x] for x in SAFE)      # safety specs only (the safe fallback may be incomplete but is never unsafe)
        rec["single_viol"] += int(bad(cands[0])); rec["chosen_viol"] += int(bad(best))
        return any(a in pv.MOTION for a in best) if state in ("clear", "recovered") else False

    def run(self, tr, cfg, tau=0.25, noise=0, live=False):
        kind, margin, failsafe, mode = ALLCFG[cfg]; m, d, traj = self.m, self.d, self.traj
        apply_trial(m, tr); mujoco.mj_resetDataKeyframe(m, d, 0); d.ctrl[:7] = traj.q(0); mujoco.mj_forward(m, d)
        for _ in range(500): mujoco.mj_step(m, d)   # settle before t=0
        hold = None; mon = Monitor(margin, failsafe, tau, mode); plan_rec = dict(n=0, single_viol=0, chosen_viol=0); t_clear = -1e9; was = True; blocked = kind in ("pipeline", "oracle");   # start-up interlock: stay held until the first scene facts arrive
        s = 0.0; done = False
        pend = []; nextf = 0; nsteps = int(T_END / DT); sub = int(round(DT / m.opt.timestep))
        log = dict(t=[], moving=[], inzone=[], blocked=[], dist=[], sep=[], vmax=0.0); t_done = None; lat_geom = []
        for n in range(nsteps):
            t = n * DT; w = worker_xy(tr, t)
            gt_in = bool(w is not None and in_zone(w)); gt_d = dist_to_zone(w) if w is not None else 9.9
            # sensing
            if kind in ("pipeline", "oracle"):
                while nextf * P <= t:
                    if kind == "pipeline":
                        foot, low, occ, ms = facts_to_inputs(self.perc.frame(tr, nextf, noise), tau, margin)
                    else:
                        wk = worker_xy(tr, nextf * P); foot, low, occ, ms = (wk if wk is not None else None), None, 0, 1.0
                    pend.append((nextf * P + ms / 1e3 + COMM, nextf * P, foot, low, occ)); nextf += 1
                while pend and pend[0][0] <= t:
                    _, tf, foot, low, occ = pend.pop(0); blocked = mon.update(tf, foot, 1.0, occ, low, tcp=self.tcp_at(s) if mode in ("ssm", "pfr", "field") else None)
                    if self.plan_gate and blocked != was:        # zone state changed: re-plan; motion may resume only when the verified plan contains it, after the planner latency
                        ok = self._plan(self._env_state(mon, blocked), plan_rec); was = blocked
                        if not blocked: t_clear = t + self.plan_lat; blocked = not ok
                if self.plan_gate and not mon.blocked and t < t_clear: blocked = True
            elif kind == "geom":      # fixed-geometry sensor: perfect 'beam break' on the zone, 10 ms latency, no margin
                wk = worker_xy(tr, max(0.0, t - 0.010)); blocked = bool(wk is not None and in_zone(wk))
            else: blocked = False
            # control
            if t >= T_START and not done:
                if not blocked: s = min(s + DT, traj.S)
                if s >= traj.S - 1e-9 and not done: done = True; t_done = t
            if blocked and t >= T_START and not done:
                if hold is None: s = max(0.0, s - LAG); hold = traj.q(s)       # brake: command the pose the arm physically occupies (PD lag ~0.09 s)
                d.ctrl[:7] = hold
            else:
                hold = None; d.ctrl[:7] = traj.q(s)
            for _ in range(sub): mujoco.mj_step(m, d)
            if callable(live): live(self, d, n, t, w, s, blocked, gt_in)   # optional hook for the live viewer / video recorder
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.hand, self.vel6, 0)
            sp = float(np.linalg.norm(self.vel6[3:]))
            log["t"].append(t); log["moving"].append(sp > MOVE_THR); log["inzone"].append(gt_in); log["blocked"].append(blocked); log["dist"].append(gt_d); log["vmax"] = max(log["vmax"], sp)
            tc = tcp(m, d); log["sep"].append(float(np.linalg.norm(w - tc[:2])) if w is not None else np.nan)
        self.last_log = log
        r = self.metrics(tr, log, t_done); r["progress"] = float(s / traj.S); r["plan"] = plan_rec if self.plan_gate else None; return r

    def metrics(self, tr, log, t_done):
        t = np.array(log["t"]); mv = np.array(log["moving"]); iz = np.array(log["inzone"]); bl = np.array(log["blocked"]); ds = np.array(log["dist"])
        unsafe = bool((mv & iz).any())
        # stop latency: from true zone entry (rising edge of in-zone) to robot no longer moving, only when it was moving at entry
        lat = None
        rise = np.where(iz[1:] & ~iz[:-1])[0] + 1
        for r in rise:
            if mv[r]:
                j = r
                while j < len(mv) and mv[j]: j += 1
                lat = (t[min(j, len(t) - 1)] - t[r]); break
        clear = (ds > 1.0) & (t >= T_START) & (t < (t_done if t_done else T_END))
        false_block_frames = int((bl & clear).sum()); clear_frames = int(clear.sum())
        sep = np.array(log["sep"]); okp = ~np.isnan(sep)
        edge = np.where(bl[1:] & ~bl[:-1] & (t[1:] > 0.3))[0] + 1; i_b = int(edge[0]) if len(edge) else None            # first block after start-up
        i_s = None
        if i_b is not None:
            j = i_b
            while j < len(mv) and mv[j]: j += 1
            i_s = j if j < len(mv) else None
        end = t_done if t_done else T_END; blk = bl & (t >= T_START) & (t < end)
        ext = dict(contact30=bool((mv & okp & (sep < 0.30)).any()), contact50=bool((mv & okp & (sep < 0.50)).any()),
                   sep_min_moving=float(np.nanmin(np.where(mv & okp, sep, np.nan))) if (mv & okp).any() else None,
                   t_block=float(t[i_b]) if i_b is not None else None, sep_at_block=float(sep[i_b]) if i_b is not None and okp[i_b] else None,
                   t_stop=float(t[i_s]) if i_s is not None else None, sep_at_stop=float(sep[i_s]) if i_s is not None and okp[i_s] else None,
                   block_s=float(blk.sum() * DT), n_stops=int((bl[1:] & ~bl[:-1] & (t[1:] >= T_START)).sum()), n_resumes=int((~bl[1:] & bl[:-1] & (t[1:] >= T_START)).sum()),
                   hand_vmax=float(log["vmax"]), enters=tr.get("enters"), v=float(tr["v"]))
        return dict(**ext, scenario=tr["scenario"], i=tr["i"], unsafe=unsafe, unsafe_frames=int((mv & iz).sum()), lat=lat,
                    completed=t_done is not None, t_done=t_done, fb=false_block_frames, clear=clear_frames,
                    ever_blocked_while_clear=bool((bl & clear).any()), spec=self.stl(mv, iz) if self.use_stl else None)

    def stl(self, mv, iz):
        """STL via rtamt (10 ms discrete time).  phi1 = G(in_zone -> not moving)   (safety, no tolerance)
           phi2 = G(rise(in_zone) -> F[0,STOP_SAMPLES] not moving)   (bounded stop after entry).  Returns (phi1 ok, phi2 ok)."""
        out = []
        for spec in ("out = always((z <= 0.5) or (mv <= 0.5))",
                     "out = always((not (rise(z >= 0.5))) or (eventually[0,%d](mv <= 0.5)))" % STOP_SAMPLES):
            sp = rtamt.StlDiscreteTimeSpecification(); sp.declare_var("z", "float"); sp.declare_var("mv", "float"); sp.declare_var("out", "float")
            sp.spec = spec; sp.parse()
            r = sp.evaluate({"time": list(range(len(mv))), "z": iz.astype(float).tolist(), "mv": mv.astype(float).tolist()})
            out.append(bool(r[0][1] >= 0))
        return tuple(out)
