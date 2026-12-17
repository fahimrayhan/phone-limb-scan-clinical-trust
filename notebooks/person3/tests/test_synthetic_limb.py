"""Sanity test of the measuring code (no GPU, no model).
Renders a cone-shaped 'forearm' with two blue tape rings and the ArUco sheet,
from 30 cameras circling it, then hides the true size behind a random scale
(like VGGT/DA3 do) and checks we recover circumference and volume."""
import numpy as np, cv2, sys
import os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import limbscan as ls

rng = np.random.default_rng(1)
H, W, F = 378, 504, 420.0
r0, k = 0.030, 0.06          # radius 3.0 cm at z=0, +0.6 cm per 10 cm
ZB1, ZB2, BAND = 0.03, 0.23, 0.012   # tape rings (20 cm apart)
SHEET_O = np.array([0.075, -0.115])  # sheet origin on table z=0

# sheet texture: 1 px = 0.5 mm
px = 0.0005
sheet = np.full((int(0.30 / px), int(0.21 / px)), 255, np.uint8)   # rows=y, cols=x
D = cv2.aruco.getPredefinedDictionary(ls.ARUCO_DICT)
for mid, (cx, cy) in ls.MARKER_CENTRES_M.items():
    m = cv2.aruco.generateImageMarker(D, mid, int(ls.MARKER_SIZE_M / px))
    x0 = int((cx + 0.03 - 0.025) / px); y0 = int((cy + 0.035 - 0.025) / px)
    sheet[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] = m
SHEET_SHIFT = np.array([0.03, 0.035])  # marker-0 centre position inside the sheet

def look_at(c, target):
    f = target - c; f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])            # world->cam rows
    return R, -R @ c

imgs, depths, extr = [], [], []
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
yy, xx = np.mgrid[0:H, 0:W]
for i in range(30):
    th = 2 * np.pi * i / 30
    c = np.array([0.42 * np.cos(th), 0.42 * np.sin(th), 0.38])
    R, t = look_at(c, np.array([0.06, 0, 0.05]))
    dirs_c = np.stack([(xx - W / 2) / F, (yy - H / 2) / F, np.ones_like(xx, float)], -1)
    dirs = dirs_c @ R                 # cam->world rotation = R^T
    o = c
    # cone: x^2+y^2 = (r0 + k z)^2 , z in [0, 0.32]
    dx, dy, dz = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    A = dx**2 + dy**2 - (k * dz)**2
    B = 2 * (o[0]*dx + o[1]*dy - (r0 + k*o[2]) * k * dz)
    C = o[0]**2 + o[1]**2 - (r0 + k*o[2])**2
    disc = B**2 - 4*A*C
    tc = np.where(disc > 0, (-B - np.sqrt(np.maximum(disc, 0))) / (2*A), np.inf)
    zc = o[2] + tc * dz
    tc = np.where((tc > 0) & (zc >= 0) & (zc <= 0.32), tc, np.inf)
    tp = np.where(dz < 0, -o[2] / dz, np.inf)          # table z=0
    tt = np.minimum(tc, tp)
    P = o + tt[..., None] * dirs
    img = np.full((H, W, 3), 120, np.uint8)
    skin = np.isfinite(tc) & (tc <= tp)
    img[skin] = (205, 160, 135)
    band = skin & ((np.abs(P[..., 2] - ZB1) < BAND/2) | (np.abs(P[..., 2] - ZB2) < BAND/2))
    img[band] = (20, 70, 220)
    tab = ~skin & np.isfinite(tp)
    sx = ((P[..., 0] - SHEET_O[0]) / px).astype(int)
    sy = (sheet.shape[0] - 1 - (P[..., 1] - SHEET_O[1]) / px).astype(int)  # rows go -y (no mirror)
    ins = tab & (sx >= 0) & (sx < sheet.shape[1]) & (sy >= 0) & (sy < sheet.shape[0])
    g = sheet[np.clip(sy, 0, sheet.shape[0]-1), np.clip(sx, 0, sheet.shape[1]-1)]
    img[ins] = g[ins][:, None]
    img = cv2.GaussianBlur(img, (3, 3), 0)
    depth = (P - c) @ R[2]           # z in camera
    depth[~np.isfinite(depth)] = 5.0
    imgs.append(img); depths.append(depth); extr.append(np.hstack([R, t[:, None]]))

# hide true scale like a model would: units = metres * 2.7, plus 0.3% depth noise
S = 2.7
depths = np.array(depths) * S * (1 + 0.003 * rng.standard_normal((30, H, W)))
extr = np.array(extr); extr[:, :, 3] *= S
rec = ls.Recon(np.array(imgs), depths, np.ones_like(depths), extr,
               np.repeat(K[None], 30, 0), model="synthetic")

# marker centres in this layout are offset by SHEET_O+SHEET_SHIFT - only relative distances matter
cv2.imwrite("synthetic_frame.jpg", cv2.cvtColor(imgs[0], cv2.COLOR_RGB2BGR)); cv2.imwrite("synthetic_frame7.jpg", cv2.cvtColor(imgs[7], cv2.COLOR_RGB2BGR))
res = ls.process(rec, keep_top_percent=100, save_ply="synthetic.ply")

r = lambda z: r0 + k * z
true_vol = np.pi * (ZB2 - ZB1) * (r(ZB1)**2 + r(ZB1)*r(ZB2) + r(ZB2)**2) / 3 * 1e6
print("\nTRUE scale", 1 / S, "| volume", round(true_vol, 1), "mL")
for d in range(0, 25, 5):
    z = ZB1 + d / 100
    key = f"circ_{d}cm"
    if key in res:
        print(f"  {key}: true {2*np.pi*r(z)*100:.2f}  measured {res[key]:.2f}")
print("tape-formula volume from TRUE circumferences:",
      round(ls.tape_volume_ml([2*np.pi*r(ZB1+d/100)*100 for d in range(0, 21, 5)]), 1))
cv2.imwrite("synthetic_frame.jpg", cv2.cvtColor(imgs[0], cv2.COLOR_RGB2BGR))
