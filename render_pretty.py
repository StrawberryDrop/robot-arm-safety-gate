"""Nicer renders for figures, slides and demos. Visual only: the evaluation code and its cached results are NOT affected.
Adds soft shadows, specular highlights, a reflective floor, a better sky, a second light and higher resolution (1280x960).
  python render_pretty.py [env] [scenario] [seed]      e.g.  python render_pretty.py bench mid 100
Writes results/pretty/<env>_<scenario>_<seed>_t*.png (a strip of frames) and a contact sheet."""
import os, sys, re
env = sys.argv[1] if len(sys.argv) > 1 else "bench"; scen = sys.argv[2] if len(sys.argv) > 2 else "mid"; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 100
os.environ["HRI_SCENE"] = env; os.environ["HRI_DETECTOR"] = "dummy"
os.environ.setdefault("MUJOCO_GL", os.environ.get("MUJOCO_GL","egl"))
import numpy as np, mujoco, scene, core
W, H = 1280, 960

def pretty_xml(**kw):
    x = scene.build_xml(**kw)
    x = x.replace('<quality shadowsize="0" offsamples="0"/>', '<quality shadowsize="4096" offsamples="8"/>')
    x = re.sub(r'<headlight [^>]*/>', '<headlight diffuse="0.30 0.30 0.30" ambient="0.30 0.30 0.32" specular="0.10 0.10 0.10"/>', x)
    x = re.sub(r'offwidth="\d+" offheight="\d+"', f'offwidth="{W}" offheight="{H}"', x)
    x = re.sub(r'<texture type="skybox"[^>]*/>', '<texture type="skybox" builtin="gradient" rgb1="0.72 0.82 0.92" rgb2="0.30 0.34 0.42" width="256" height="1536"/>', x)
    x = re.sub(r'<light castshadow="false"[^>]*/>',
               '<light castshadow="true" pos="1.5 -1.5 3.5" dir="-0.3 0.3 -1" directional="false" diffuse="0.75 0.72 0.68" specular="0.3 0.3 0.3"/>'
               '<light castshadow="false" pos="-1.5 1.5 3.0" dir="0.4 -0.4 -1" diffuse="0.25 0.28 0.32"/>', x)
    # soft reflective, slightly glossy floor and furniture materials
    x = re.sub(r'<material name="(gp|wood|rubber|tiles)" ', lambda m: f'<material name="{m.group(1)}" reflectance="0.12" specular="0.3" shininess="0.4" ', x)
    return x

def load_pretty(**kw):
    path = os.path.join(scene.PANDA_DIR, "_hri_scene_pretty.xml")
    open(path, "w").write(pretty_xml(**kw))
    m = mujoco.MjModel.from_xml_path(path)
    col = scene.envs.P["robot"]
    if col is not None:
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link0")
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            if b and m.body_rootid[b] == root and m.geom_group[g] != 3: m.geom_matid[g] = -1; m.geom_rgba[g] = col
    return m

m = load_pretty()
perc = core.Perception(m=m)
tr = core.make_trial(scen, seed - 100 if seed >= 100 else seed)
core.apply_trial(m, tr)
rend = mujoco.Renderer(m, H, W)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "pretty"); os.makedirs(out, exist_ok=True)
import PIL.Image as I
frames = []
for t in (0.4, 1.6, 2.6, 3.6):
    perc.set_pose(tr, t); rend.update_scene(perc.d, camera="cam"); img = rend.render()
    p = os.path.join(out, f"{env}_{scen}_{seed}_t{t:.1f}.png"); I.fromarray(img).save(p); frames.append(img); print(p)
sheet = np.concatenate([np.concatenate(frames[:2], 1), np.concatenate(frames[2:], 1)], 0)
I.fromarray(sheet).resize((W, H)).save(os.path.join(out, f"{env}_{scen}_{seed}_sheet.png"))
