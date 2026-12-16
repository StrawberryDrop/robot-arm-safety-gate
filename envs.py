"""Three realistic environment profiles modelled on three reference photos, plus the original plain scene.
Select with the environment variable HRI_SCENE = default | bench | gantry | simtable   (alias: lab = bench).
All profiles share the same robot kinematics, restricted zone and worker paths, so the safety logic and the metrics are
directly comparable. They differ in room, lighting, furniture, camera pose and field of view, robot colour and worker appearance.
Every static furniture geom is named lab_* so the monitor's depth check treats it as known background; nothing is placed over the
zone footprint (+0.45 m margin) or on the worker's walking line (x 0.4 to 0.7, y -1.5 to -0.3)."""
import os

ENV = os.environ.get("HRI_SCENE", "default"); ENV = {"lab": "bench"}.get(ENV, ENV)

PROFILES = {
    # name: camera position, camera target, field of view, worker style, robot colour (None = original white), floor material, demo viewer (lookat xyz, distance, azimuth, elevation)
    "default":  dict(cam_pos=(2.6, -2.4, 2.2), cam_target=(0.55, -0.3, 0.45), fovy=48, worker="vest", robot=None, floor="gp",
                     view=(0.5, -0.1, 0.3, 5.0, 120, -35), title="Plain simulation (original)"),
    "bench":    dict(cam_pos=(2.4, -2.2, 1.7), cam_target=(0.55, -0.25, 0.55), fovy=52, worker="sweater", robot=(0.78, 0.10, 0.10, 1), floor="wood",
                     view=(0.4, -0.1, 0.6, 4.2, 125, -20), title="Collaborative bench lab (photo 1)"),
    "gantry":   dict(cam_pos=(2.0, -2.8, 2.6), cam_target=(0.55, -0.2, 0.35), fovy=50, worker="tee", robot=(0.72, 0.74, 0.78, 1), floor="rubber",
                     view=(0.3, 0.2, 0.6, 5.0, 125, -22), title="Robotics lab with ceiling gantry (photo 2)"),
    "simtable": dict(cam_pos=(1.2, -3.0, 1.6), cam_target=(0.5, -0.2, 0.45), fovy=50, worker="vest", robot=None, floor="tiles",
                     view=(0.8, -0.1, 0.5, 4.6, 140, -22), title="Simulated tabletop cell (photo 3)"),
}
P = PROFILES[ENV]

TEXTURES = """
    <texture type="2d" name="wood" builtin="flat" mark="random" random="0.12" rgb1="0.66 0.50 0.34" rgb2="0.66 0.50 0.34" markrgb="0.50 0.36 0.22" width="512" height="512"/>
    <material name="wood" texture="wood" texuniform="true" texrepeat="5 5"/>
    <texture type="2d" name="rubber" builtin="flat" mark="random" random="0.08" rgb1="0.27 0.28 0.30" rgb2="0.27 0.28 0.30" markrgb="0.36 0.37 0.39" width="512" height="512"/>
    <material name="rubber" texture="rubber" texuniform="true" texrepeat="5 5"/>
    <texture type="2d" name="tiles" builtin="checker" mark="edge" rgb1="0.62 0.47 0.33" rgb2="0.57 0.42 0.29" markrgb="0.35 0.26 0.18" width="400" height="400"/>
    <material name="tiles" texture="tiles" texuniform="true" texrepeat="4 4"/>"""

def G(n, t, extra, rgba): return f'<geom name="lab_{n}" type="{t}" {extra} rgba="{rgba}" contype="0" conaffinity="0"/>'

def worker_body(top, arm, fore, legs, shoes, hair, extras=()):
    sk = "0.86 0.68 0.55 1"
    g = lambda n, t, extra, rgba: f'<geom name="{n}" type="{t}" {extra} rgba="{rgba}" contype="0" conaffinity="0"/>'
    parts = [
     g("w_head", "ellipsoid", 'pos="0 0 1.62" size="0.085 0.075 0.11"', sk),
     g("w_hair", "ellipsoid", 'pos="-0.01 0 1.69" size="0.092 0.082 0.06"', hair),
     g("w_neck", "capsule", 'fromto="0 0 1.50 0 0 1.55" size="0.045"', sk),
     g("w_torso", "box", 'pos="0 0 1.22" size="0.11 0.19 0.30"', top),
     g("w_pelvis", "box", 'pos="0 0 0.92" size="0.10 0.16 0.10"', legs),
     g("w_thighL", "capsule", 'fromto="0 0.09 0.90 0.06 0.09 0.50" size="0.075"', legs),
     g("w_thighR", "capsule", 'fromto="0 -0.09 0.90 -0.06 -0.09 0.50" size="0.075"', legs),
     g("w_shinL", "capsule", 'fromto="0.06 0.09 0.50 0.0 0.09 0.10" size="0.058"', legs),
     g("w_shinR", "capsule", 'fromto="-0.06 -0.09 0.50 0.0 -0.09 0.10" size="0.058"', legs),
     g("w_footL", "box", 'pos="0.05 0.09 0.04" size="0.13 0.05 0.04"', shoes),
     g("w_footR", "box", 'pos="0.05 -0.09 0.04" size="0.13 0.05 0.04"', shoes),
     g("w_uarmL", "capsule", 'fromto="0 0.22 1.42 0.03 0.27 1.15" size="0.052"', arm),
     g("w_uarmR", "capsule", 'fromto="0 -0.22 1.42 -0.03 -0.27 1.15" size="0.052"', arm),
     g("w_farmL", "capsule", 'fromto="0.03 0.27 1.15 0.12 0.27 0.90" size="0.045"', fore),
     g("w_farmR", "capsule", 'fromto="-0.03 -0.27 1.15 0.0 -0.27 0.90" size="0.045"', fore),
     g("w_handL", "sphere", 'pos="0.13 0.27 0.85" size="0.04"', sk),
     g("w_handR", "sphere", 'pos="0.0 -0.27 0.85" size="0.04"', sk)] + [e(g) for e in extras]
    return '<body name="worker" mocap="true" pos="0 0 -5">' + "".join(parts) + '</body>'

def worker_xml_style(style):
    if style == "sweater":    # photo 1: grey sweater, light jeans, glasses
        glasses = [lambda g, y=y: g(f"w_gl{y}", "cylinder", f'pos="0.078 {y} 1.63" size="0.027 0.004" euler="0 90 0"', "0.05 0.05 0.05 1") for y in (0.035, -0.035)]
        return worker_body("0.55 0.56 0.58 1", "0.55 0.56 0.58 1", "0.55 0.56 0.58 1", "0.72 0.74 0.72 1", "0.85 0.85 0.85 1", "0.10 0.08 0.07 1", glasses)
    if style == "tee":        # photo 2: dark grey t-shirt, black jeans, curly dark hair, holding a red paddle
        paddle = [lambda g: g("w_paddle", "cylinder", 'pos="0.22 0.27 0.95" size="0.095 0.008" euler="0 80 0"', "0.8 0.08 0.08 1"),
                  lambda g: g("w_paddle_h", "capsule", 'fromto="0.13 0.27 0.87 0.19 0.27 0.90" size="0.014"', "0.55 0.38 0.22 1")]
        return worker_body("0.22 0.23 0.25 1", "0.22 0.23 0.25 1", "0.86 0.68 0.55 1", "0.10 0.10 0.12 1", "0.08 0.08 0.08 1", "0.07 0.05 0.04 1", paddle)
    return None

def legs_table(name, cx, cy, hx, hy, h, rgba, top_rgba, thick=0.025):
    t = [G(f"{name}_top", "box", f'pos="{cx} {cy} {h}" size="{hx} {hy} {thick}"', top_rgba)]
    for sx in (-1, 1):
        for sy in (-1, 1): t.append(G(f"{name}_leg{sx}{sy}", "box", f'pos="{cx+sx*(hx-0.04)} {cy+sy*(hy-0.04)} {h/2}" size="0.025 0.025 {h/2}"', rgba))
    return t

def lab_xml():
    dark = "0.12 0.12 0.13 1"; metal = "0.55 0.57 0.6 1"; o = [G("basecyl", "cylinder", 'pos="0 0 0.012" size="0.2 0.012"', dark)]
    if ENV == "bench":
        wall = "0.93 0.93 0.91 1"; wood = "0.55 0.38 0.22 1"
        o += [G("wall_back", "box", 'pos="-1.6 -0.8 1.5" size="0.02 3.4 1.5"', wall), G("wall_side", "box", 'pos="1.1 2.0 1.5" size="2.7 0.02 1.5"', wall),
              G("window", "box", 'pos="2.3 1.97 1.65" size="0.7 0.01 0.5"', "0.72 0.86 1 1"), G("window_frame", "box", 'pos="2.3 1.98 1.65" size="0.74 0.005 0.54"', "0.85 0.85 0.85 1"),
              G("window_bar", "box", 'pos="2.3 1.96 1.65" size="0.01 0.01 0.5"', "0.85 0.85 0.85 1")]
        o += legs_table("tA", -1.2, 0.3, 0.32, 1.0, 0.75, metal, wood) + legs_table("tB", 0.6, 1.6, 1.0, 0.32, 0.75, metal, wood)
        cube = lambda n, x, y, c: G(n, "box", f'pos="{x} {y} 0.805" size="0.03 0.03 0.03"', c)
        o += [cube("cube1", -1.15, 0.0, "0.9 0.2 0.15 1"), cube("cube2", -1.2, 0.07, "0.15 0.4 0.9 1"), cube("cube3", -1.1, 0.1, "0.95 0.8 0.15 1"), cube("cube4", -1.2, -0.1, "0.2 0.7 0.3 1"),
              G("marker", "box", 'pos="-1.0 -0.2 0.777" size="0.03 0.02 0.002"', "0.85 0.1 0.1 1")]
        for i, (x, c) in enumerate([(0.1, "0.85 0.15 0.12 1"), (0.22, "0.85 0.15 0.12 1"), (0.34, "0.92 0.92 0.92 1")]): o.append(G(f"can{i}", "cylinder", f'pos="{x} 1.6 0.81" size="0.035 0.04"', c))
        o += [G("monitor", "box", 'pos="-1.3 0.85 0.98" size="0.02 0.28 0.17"', dark), G("monitor_foot", "box", 'pos="-1.3 0.85 0.8" size="0.08 0.1 0.01"', dark),
              G("keyboard", "box", 'pos="-1.05 0.85 0.78" size="0.08 0.2 0.008"', "0.2 0.2 0.22 1")]
        for k, (dx, dy) in enumerate([(0.12, 0.0), (-0.06, 0.1), (-0.06, -0.1)]): o.append(G(f"tripod{k}", "capsule", f'fromto="2.9 1.4 1.4 {2.9+dx} {1.4+dy} 0.0" size="0.012"', dark))
        o += [G("tripod_cam", "box", 'pos="2.9 1.4 1.5" size="0.1 0.06 0.06"', dark), G("tripod_lens", "cylinder", 'pos="2.78 1.4 1.5" size="0.035 0.05" euler="0 90 0"', "0.3 0.3 0.35 1"),
              G("cabinet", "box", 'pos="3.5 -1.6 0.55" size="0.3 0.6 0.55"', "0.62 0.64 0.66 1")]
    elif ENV == "gantry":
        black = "0.04 0.04 0.05 1"; grey = "0.70 0.72 0.75 1"
        o += [G("curtain_back", "box", 'pos="-2.0 -0.2 1.6" size="0.02 3.4 1.6"', black), G("curtain_side", "box", 'pos="0.8 2.7 1.6" size="2.9 0.02 1.6"', black),
              G("curtain_fold", "box", 'pos="-1.97 -0.2 1.6" size="0.015 3.4 1.6"', "0.07 0.07 0.08 1")]
        for y in (-2.0, 0.0, 2.0): o.append(G(f"beamx{int(y)}", "box", f'pos="0.5 {y} 2.9" size="3.0 0.08 0.1"', grey))
        for x in (-1.0, 1.0, 3.0): o.append(G(f"beamy{int(x)}", "box", f'pos="{x} 0.0 2.9" size="0.08 3.0 0.1"', grey))
        # static ceiling-mounted arm hanging over the table-tennis table (decor only)
        o += [G("rig_mount", "box", 'pos="1.0 1.6 2.75" size="0.16 0.16 0.08"', "0.9 0.9 0.92 1"), G("rig_col", "capsule", 'fromto="1.0 1.6 2.7 1.0 1.6 2.0" size="0.07"', "0.85 0.86 0.88 1"),
              G("rig_elbow", "sphere", 'pos="1.0 1.6 2.0" size="0.08"', "0.6 0.62 0.65 1"), G("rig_fore", "capsule", 'fromto="1.0 1.6 2.0 1.05 1.2 1.15" size="0.05"', "0.85 0.86 0.88 1"),
              G("rig_tool", "capsule", 'fromto="1.05 1.2 1.15 1.1 1.0 1.0" size="0.03"', dark)]
        # table-tennis table along the back, net, legs
        o += legs_table("pp", -0.2, 1.65, 1.37, 0.76, 0.74, dark, "0.10 0.22 0.45 1")
        o += [G("pp_line", "box", 'pos="-0.2 1.65 0.766" size="1.37 0.01 0.001"', "0.95 0.95 0.95 1"), G("pp_net", "box", 'pos="-0.2 1.65 0.82" size="0.006 0.79 0.075"', "0.15 0.15 0.15 1"),
              G("pp_ball", "sphere", 'pos="0.5 1.55 0.8" size="0.02"', "0.97 0.95 0.9 1")]
        o += [G("pc_tower", "box", 'pos="-1.7 -1.2 0.25" size="0.1 0.2 0.25"', dark), G("tripod_cam", "box", 'pos="2.2 2.2 1.5" size="0.1 0.06 0.06"', dark)]
        for k, (dx, dy) in enumerate([(0.12, 0.0), (-0.06, 0.1), (-0.06, -0.1)]): o.append(G(f"tripod{k}", "capsule", f'fromto="2.2 2.2 1.4 {2.2+dx} {2.2+dy} 0.0" size="0.012"', dark))
    elif ENV == "simtable":
        wall = "0.60 0.62 0.65 1"; white = "0.95 0.95 0.95 1"
        o += [G("wall_back", "box", 'pos="-1.8 -0.4 1.5" size="0.02 3.2 1.5"', wall), G("wall_side", "box", 'pos="1.0 2.6 1.5" size="2.9 0.02 1.5"', wall)]
        o += legs_table("tw", 1.85, 0.0, 0.35, 0.55, 0.70, "0.45 0.47 0.5 1", white, 0.02)
        for i, (x, y, c) in enumerate([(1.7, -0.25, "0.82 0.12 0.10 1"), (1.85, -0.1, "0.82 0.12 0.10 1"), (1.7, 0.1, "0.82 0.12 0.10 1"), (1.95, 0.25, "0.92 0.92 0.92 1"), (1.75, 0.35, "0.92 0.92 0.92 1")]):
            o.append(G(f"can{i}", "cylinder", f'pos="{x} {y} 0.76" size="0.033 0.04"', c))
        o += [G("mob_slab", "box", 'pos="0 0 0.02" size="0.28 0.28 0.02"', "0.08 0.08 0.09 1")]
        for sx in (-1, 1):
            for sy in (-1, 1): o.append(G(f"mob_wheel{sx}{sy}", "cylinder", f'pos="{sx*0.22} {sy*0.22} 0.03" size="0.03 0.03" euler="90 0 0"', "0.05 0.05 0.05 1"))
    return "\n    ".join(o)
