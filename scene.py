"""MuJoCo scene: Franka Panda (DeepMind MuJoCo Menagerie) + restricted zone + scripted worker."""
import os, re, numpy as np, mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
MENAGERIE = os.environ.get("MENAGERIE", os.path.join(HERE, "mujoco_menagerie"))
PANDA_DIR = os.path.join(MENAGERIE, "franka_emika_panda")

ZONE = (0.35, 0.75, -0.35, 0.15)          # x0, x1, y0, y1 (m) restricted zone on the floor
PICK = np.array([0.45, 0.40]); PLACE = np.array([0.55, -0.10])
CAM_POS = np.array([2.6, -2.4, 2.2]); CAM_TARGET = np.array([0.55, -0.3, 0.45])
IMG_W, IMG_H = 480, 360
import envs
from envs import ENV, lab_xml, worker_xml_style
CAM_POS = np.array(envs.P["cam_pos"], float); CAM_TARGET = np.array(envs.P["cam_target"], float)   # per-environment camera (see envs.py)
VIEW = envs.P["view"]

# ---- realism (visual only; HRI_REALISM=0 restores the original plain rendering used for the first set of results) ----
REAL = os.environ.get("HRI_REALISM", "1") != "0"
LIGHT_HEADLIGHT = 0.30
LIGHT_DIFFUSE = np.array([[0.55, 0.54, 0.52], [0.25, 0.28, 0.32]])      # key light (casts soft shadows) + fill light

def realism(x):
    """soft shadows, specular highlights, a faintly reflective floor, two lights, a better sky and a rounder worker"""
    x = x.replace('<quality shadowsize="0" offsamples="0"/>', '<quality shadowsize="4096" offsamples="8"/>')
    x = re.sub(r'<headlight [^>]*/>', f'<headlight diffuse="{LIGHT_HEADLIGHT} {LIGHT_HEADLIGHT} {LIGHT_HEADLIGHT}" ambient="0.30 0.30 0.32" specular="0.10 0.10 0.10"/>', x)
    x = re.sub(r'<texture type="skybox"[^>]*/>', '<texture type="skybox" builtin="gradient" rgb1="0.72 0.82 0.92" rgb2="0.30 0.34 0.42" width="256" height="1536"/>', x)
    x = re.sub(r'<light castshadow="false"[^>]*/>',
               '<light castshadow="true" pos="1.5 -1.5 3.5" dir="-0.3 0.3 -1" directional="false" diffuse="0.55 0.54 0.52" specular="0.15 0.15 0.15"/>'
               '<light castshadow="false" pos="-1.5 1.5 3.0" dir="0.4 -0.4 -1" diffuse="0.25 0.28 0.32"/>', x)
    x = re.sub(r'<material name="(gp|wood|rubber|tiles)" ', lambda m: f'<material name="{m.group(1)}" reflectance="0.04" specular="0.12" shininess="0.3" ', x)
    t = re.search(r'<geom name="w_torso" type="box"[^>]*? rgba="([^"]*)"', x); rgba = t.group(1) if t else "0.55 0.56 0.58 1"
    x = re.sub(r'<geom name="w_torso" type="box" pos="0 0 1.22" size="0.11 0.19 0.30"', '<geom name="w_torso" type="ellipsoid" pos="0 0 1.22" size="0.115 0.17 0.30"', x)
    x = re.sub(r'<geom name="w_pelvis" type="box" pos="0 0 0.92" size="0.10 0.16 0.10"', '<geom name="w_pelvis" type="ellipsoid" pos="0 0 0.92" size="0.105 0.16 0.11"', x)
    x = re.sub(r'<geom name="(w_foot[LR])" type="box" (pos="[^"]*") size="0.13 0.05 0.04"', r'<geom name="\1" type="ellipsoid" \2 size="0.13 0.055 0.045"', x)
    x = x.replace('<geom name="w_neck"', f'<geom name="w_shoulders" type="capsule" fromto="0 0.20 1.42 0 -0.20 1.42" size="0.06" rgba="{rgba}" contype="0" conaffinity="0"/><geom name="w_neck"', 1)
    return x

def worker_xml():
    if envs.P["worker"] != "vest": return worker_xml_style(envs.P["worker"])
    # articulated-looking figure from capsules/boxes: hi-vis jacket, dark trousers, boots, helmet; ~1.75 m tall
    sk="0.85 0.65 0.52 1"; vest="0.97 0.5 0.05 1"; tr="0.12 0.14 0.28 1"; bt="0.08 0.08 0.08 1"; hm="0.95 0.85 0.1 1"; sh="0.85 0.88 0.9 1"
    g=lambda n,t,extra,rgba: f'<geom name="{n}" type="{t}" {extra} rgba="{rgba}" contype="0" conaffinity="0"/>'
    parts=[
     g("w_head","ellipsoid",'pos="0 0 1.62" size="0.085 0.075 0.11"',sk),
     g("w_helmet","ellipsoid",'pos="0 0 1.69" size="0.10 0.09 0.065"',hm),
     g("w_neck","capsule",'fromto="0 0 1.50 0 0 1.55" size="0.045"',sk),
     g("w_torso","box",'pos="0 0 1.22" size="0.11 0.19 0.30"',vest),
     g("w_shirt","box",'pos="0 0 1.30" size="0.112 0.10 0.12"',sh),
     g("w_pelvis","box",'pos="0 0 0.92" size="0.10 0.16 0.10"',tr),
     g("w_thighL","capsule",'fromto="0 0.09 0.90 0.06 0.09 0.50" size="0.075"',tr),
     g("w_thighR","capsule",'fromto="0 -0.09 0.90 -0.06 -0.09 0.50" size="0.075"',tr),
     g("w_shinL","capsule",'fromto="0.06 0.09 0.50 0.0 0.09 0.10" size="0.058"',tr),
     g("w_shinR","capsule",'fromto="-0.06 -0.09 0.50 0.0 -0.09 0.10" size="0.058"',tr),
     g("w_footL","box",'pos="0.05 0.09 0.04" size="0.13 0.05 0.04"',bt),
     g("w_footR","box",'pos="0.05 -0.09 0.04" size="0.13 0.05 0.04"',bt),
     g("w_uarmL","capsule",'fromto="0 0.22 1.42 0.03 0.27 1.15" size="0.052"',vest),
     g("w_uarmR","capsule",'fromto="0 -0.22 1.42 -0.03 -0.27 1.15" size="0.052"',vest),
     g("w_farmL","capsule",'fromto="0.03 0.27 1.15 0.12 0.27 0.90" size="0.045"',sk),
     g("w_farmR","capsule",'fromto="-0.03 -0.27 1.15 0.0 -0.27 0.90" size="0.045"',sk),
     g("w_handL","sphere",'pos="0.13 0.27 0.85" size="0.04"',sk),
     g("w_handR","sphere",'pos="0.0 -0.27 0.85" size="0.04"',sk)]
    return '<body name="worker" mocap="true" pos="0 0 -5">' + "".join(parts) + '</body>'


def build_xml(crate_xy=(5.0, 5.0), light=1.0):
    x = _build_xml(crate_xy, light)
    return realism(x) if REAL else x

def _build_xml(crate_xy=(5.0, 5.0), light=1.0):
    x0, x1, y0, y1 = ZONE
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    hx, hy = (x1 - x0) / 2, (y1 - y0) / 2
    return f"""
<mujoco model="hri scene">
  <include file="panda.xml"/>
  <statistic center="0.5 0 0.3" extent="1.5"/>
  <visual><quality shadowsize="0" offsamples="0"/><headlight diffuse="{0.6*light:.3f} {0.6*light:.3f} {0.6*light:.3f}" ambient="0.35 0.35 0.35" specular="0 0 0"/>
          <global offwidth="{IMG_W}" offheight="{IMG_H}"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.6 0.7 0.8" rgb2="0.2 0.2 0.25" width="256" height="1536"/>
    <texture type="2d" name="gp" builtin="checker" mark="edge" rgb1="0.55 0.55 0.58" rgb2="0.5 0.5 0.53" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="gp" texture="gp" texuniform="true" texrepeat="6 6"/>
{envs.TEXTURES}
  </asset>
  <worldbody>
    <light castshadow="false" pos="0 0 3" dir="0 0 -1" directional="true" diffuse="{0.8*light:.3f} {0.8*light:.3f} {0.8*light:.3f}"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="{envs.P['floor']}"/>
    {lab_xml() if ENV != 'default' else ''}
    <geom name="zone_marker" type="box" pos="{cx} {cy} 0.004" size="{hx} {hy} 0.004" rgba="0.9 0.1 0.1 0.55" contype="0" conaffinity="0"/>
    <geom name="station" type="box" pos="{PLACE[0]} {PLACE[1]} 0.02" size="0.07 0.07 0.02" rgba="0.2 0.5 0.2 1" contype="0" conaffinity="0"/>
    <geom name="crate" type="box" pos="{crate_xy[0]} {crate_xy[1]} 0.45" size="0.25 0.25 0.45" rgba="0.55 0.4 0.25 1" contype="0" conaffinity="0"/>
    <body name="part" mocap="true" pos="{PICK[0]} {PICK[1]} 0.03">
      <geom name="part_g" type="box" size="0.025 0.025 0.025" rgba="0.1 0.3 0.9 1" contype="0" conaffinity="0"/></body>
    <body name="cam_target" mocap="true" pos="{CAM_TARGET[0]} {CAM_TARGET[1]} {CAM_TARGET[2]}"/>
    <camera name="cam" mode="targetbody" target="cam_target" pos="{CAM_POS[0]} {CAM_POS[1]} {CAM_POS[2]}" fovy="{envs.P['fovy']}"/>
    {worker_xml()}
  </worldbody>
</mujoco>"""

def load_model(**kw):
    path = os.path.join(PANDA_DIR, "_hri_scene.xml")
    with open(path, "w") as f: f.write(build_xml(**kw))
    m = mujoco.MjModel.from_xml_path(path)
    col = envs.P["robot"]
    if col is not None:        # recolour the arm for this environment (visual only)
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link0")
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if b and m.body_rootid[b] == root and m.geom_group[g] != 3: m.geom_matid[g] = -1; m.geom_rgba[g] = col
    return m

def in_zone(xy, margin=0.0):
    x0, x1, y0, y1 = ZONE
    return (x0 - margin <= xy[0] <= x1 + margin) and (y0 - margin <= xy[1] <= y1 + margin)

def dist_to_zone(xy):
    x0, x1, y0, y1 = ZONE
    dx = max(x0 - xy[0], 0, xy[0] - x1); dy = max(y0 - xy[1], 0, xy[1] - y1)
    return float(np.hypot(dx, dy))
