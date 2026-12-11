import os, sys, time
sys.path.insert(0, r"E:\PhotoCAD-SynthLab")
from src.gpu_guard import enforce_gpu0
enforce_gpu0()
import numpy as np, mitsuba as mi, drjit as dr
mi.set_variant("cuda_ad_rgb")
from src.render_scene import _build_mi_mesh, _make_baseplate_mesh

def tape_mesh(bsdf):
    v = np.array([[-10,-40,0.05],[10,-40,0.05],[10,40,0.05],[-10,40,0.05]],np.float32)
    f = np.array([[0,1,2],[0,2,3]],np.uint32); n = np.tile([[0,0,1]],(4,1)).astype(np.float32)
    uv = np.array([[0,0],[1,0],[1,1],[0,1]],np.float32)
    return _build_mi_mesh("tape", v, f, normals=n, uvs=uv, bsdf=bsdf)

nm = np.zeros((64,64,3),np.float32); nm[...,2]=1.0; nm = nm*0.5+0.5
haze = np.full((64,64,1),0.05,np.float32)
variants = {
 "thin": {"type":"thindielectric","int_ior":1.5},
 "nm_blend": {"type":"normalmap","normalmap":{"type":"bitmap","bitmap":mi.Bitmap(nm),"raw":True},
     "bsdf":{"type":"blendbsdf","weight":{"type":"bitmap","bitmap":mi.Bitmap(haze),"raw":True},
        "bsdf_0":{"type":"thindielectric","int_ior":1.5},
        "bsdf_1":{"type":"twosided","bsdf":{"type":"diffuse","reflectance":{"type":"rgb","value":[0.8,0.8,0.8]}}}}},
}
for integ in ["path","volpath"]:
    for name, bd in variants.items():
        board = mi.load_dict({"type":"diffuse","reflectance":{"type":"rgb","value":[0.6,0.6,0.6]}})
        scene = mi.load_dict({"type":"scene","integrator":{"type":integ,"max_depth":6},
          "sensor":{"type":"perspective","fov":40,"to_world":mi.ScalarTransform4f().look_at(origin=[0,0,150],target=[0,0,0],up=[0,1,0]),
                    "film":{"type":"hdrfilm","width":256,"height":256},"sampler":{"type":"independent","sample_count":64}},
          "light":{"type":"rectangle","to_world":mi.ScalarTransform4f().look_at(origin=[60,0,100],target=[0,0,0],up=[0,0,1])@mi.ScalarTransform4f().scale([5,5,1]),
                   "emitter":{"type":"area","radiance":{"type":"rgb","value":[400,400,400]}}},
          "board":_make_baseplate_mesh(200.0, board), "tape": tape_mesh(mi.load_dict(bd))})
        t=time.perf_counter(); img = np.array(mi.render(scene)); dt=time.perf_counter()-t
        L = img.mean(-1)
        inside = L[100:156, 120:136].mean(); outside = L[100:156, 60:90].mean(); noise = L[100:156,120:136].std()
        print(f"{integ:8s} {name:9s} under_tape={inside:.4f} board={outside:.4f} ratio={inside/outside:.3f} std_in={noise:.4f} t={dt*1000:.0f}ms")
