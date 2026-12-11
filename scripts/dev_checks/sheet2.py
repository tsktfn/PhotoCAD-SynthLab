import sys, numpy as np
from PIL import Image
d = r"E:\PhotoCAD-SynthLab\outputs\v2\_smoke"
pal = np.array([[0,0,0],[45,130,255],[30,245,95],[255,155,20],[235,50,220]],np.uint8)
tiles=[]
for i in [int(x) for x in sys.argv[1].split(",")]:
    rgb = np.array(Image.open(f"{d}\\s{i}.jpg")); m = np.array(Image.open(f"{d}\\s{i}_mask.png"))//60
    aux = np.array(Image.open(f"{d}\\s{i}_aux.png"))//12
    ov = rgb.astype(np.float32); fg = m>0; ov[fg] = ov[fg]*0.5 + pal[m[fg]]*0.5
    tb = (aux & 1)>0; ov[tb] = ov[tb]*0.6 + np.array([255,255,0])*0.4
    ds = (aux & 2)>0; ov[ds] = ov[ds]*0.6 + np.array([255,0,0])*0.4
    sh = (aux & 16)>0; ov[sh] = np.array([255,0,0])
    row = np.concatenate([rgb, ov.astype(np.uint8)], 1)
    tiles.append(np.array(Image.fromarray(row).resize((1024,512))))
Image.fromarray(np.concatenate(tiles,0)).save(f"{d}\\{sys.argv[2]}", quality=88)
