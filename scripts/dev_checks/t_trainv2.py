import sys, time
sys.path.insert(0, r"E:\PhotoCAD-SynthLab")
from scripts import train_v2 as T
import torch, numpy as np
from torch.utils.data import DataLoader, Subset
ds = T.SynthMetalDatasetV2(T.V2_ROOT / "val", train=True, has_aux=True, p_neg_focus=1.0)
t=time.time()
for i in range(12):
    x,y,tags,aux = ds[i]
    assert x.shape==(3,672,672) and y.shape==(672,672), (x.shape,y.shape)
print("train-mode ok", round((time.time()-t)/12,3),"s/item", torch.unique(y).tolist(), tags.tolist())
vs = T.SynthMetalDatasetV2(T.V2_ROOT / "val", train=False, has_aux=True)
x,y,tags,aux = vs[0]; print("val", x.shape, y.shape, aux.shape, aux.dtype, np.unique(aux.numpy()).tolist())
v1 = T.SynthMetalDatasetV2(T.V1_ROOT / "val", train=False, has_aux=False)
x,y,tags,aux = v1[0]; print("v1val", x.shape, y.shape, aux.shape, tags.tolist())
dev = torch.device("cuda:0")
ck = torch.load(T.CKPT_DIR / "best_model.pt", map_location="cpu", weights_only=False)
m = T.build_model(dev, ck["model_state_dict"])
crit = T.IndustrialMetalSegLoss().to(dev)
idx = [i for i in range(len(vs)) if vs.manifest[i]["v2_flags"].get("small_hole")][:4] + [i for i in range(len(vs)) if vs.manifest[i]["v2_flags"].get("has_tape")][:4]
r = T.evaluate_full(m, DataLoader(Subset(vs, idx), batch_size=4), crit, dev, True, True)
print({k: r[k] for k in ("loss","hard_negative_fp_rate","hard_negative_px","small_slot")})
print({s: (r[s]["n_images"], r[s]["mIoU_all5"]) for s in T.SUBSETS})
r1 = T.evaluate_full(m, DataLoader(Subset(v1, [0,1,2,3]), batch_size=4), crit, dev, False, False)
print("v1val4", r1["all"]["mIoU_all5"], r1["hard_negative_fp_rate"])
