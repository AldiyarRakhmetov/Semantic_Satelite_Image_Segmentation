import os, cv2, numpy as np


EXTS = (".jpg", ".jpeg", ".png")

COLOR_TO_CLASS = {
    (255, 255, 0): 0,    # urban (cyan)
    (0, 255, 255): 1,    # agriculture (yellow)
    (255, 0, 255): 2,    # rangeland (magenta)
    (0, 255, 0): 3,      # forest_land (green)
    (255, 0, 0): 4,      # water (blue)
    (255, 255, 255): 5,  # barren_land (white)
    (0, 0, 0): 6,        # unknown (black)
}

def mask_to_ids(mask_bgr):
    m = (mask_bgr >= 128).astype(np.uint8) * 255   
    ids = np.full(m.shape[:2], 6, dtype=np.uint8) 
    for (b, g, r), c in COLOR_TO_CLASS.items():
        ids[(m[..., 0] == b) & (m[..., 1] == g) & (m[..., 2] == r)] = c
    return ids


def find_pairs(folder):
    imgs, masks = {}, {}
    for f in os.listdir(folder):
        name, ext = os.path.splitext(f)
        if ext.lower() not in EXTS:
            continue
        if name.endswith("_sat"):
            imgs[name[:-4]] = f"{folder}/{f}"
        elif name.endswith("_mask"):
            masks[name[:-5]] = f"{folder}/{f}"

    pairs = [(imgs[k], masks[k]) for k in sorted(imgs) if k in masks]
    print(f"{folder}: {len(imgs)} images, {len(masks)} masks, {len(pairs)} pairs")
    if set(imgs) - set(masks):
        print("images without mask:", sorted(set(imgs) - set(masks))[:10])
    if set(masks) - set(imgs):
        print("masks without image:", sorted(set(masks) - set(imgs))[:10])
    return pairs


def tile_pair(img_path, mask_path, out_img_dir, out_mask_dir):
    img = cv2.imread(img_path)
    mask = cv2.imread(mask_path)                     
    if img is None or mask is None:
        print("failed to read:", img_path, mask_path)
        return
    if img.shape[:2] != mask.shape[:2]:
        print("size mismatch:", img_path, img.shape[:2], mask.shape[:2])
        return

    mask = mask_to_ids(mask)
    h, w = mask.shape

    pdh = (h - 256) % 256
    pdw = (w - 256) % 256
    ph = (256 - pdh) % 256 if h > 256 else 256 - h
    pw = (256 - pdw) % 256 if w > 256 else 256 - w
    img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
    mask = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=6)

    base = os.path.splitext(os.path.basename(img_path))[0]
    for y in range(0, img.shape[0] - 256 + 1, 256):
        for x in range(0, img.shape[1] - 256 + 1, 256):
            name = f"{base}_{y}_{x}.png"
            cv2.imwrite(f"{out_img_dir}/{name}", img[y:y+256, x:x+256])
            cv2.imwrite(f"{out_mask_dir}/{name}", mask[y:y+256, x:x+256])

for split in ["train", "valid", "test"]:
    src = f"POV_dataset/{split}"
    dst_i, dst_m = f"data/{split}/images", f"data/{split}/masks"
    os.makedirs(dst_i, exist_ok=True); os.makedirs(dst_m, exist_ok=True)
    for img_path, mask_path in find_pairs(src):
        tile_pair(img_path, mask_path, dst_i, dst_m)