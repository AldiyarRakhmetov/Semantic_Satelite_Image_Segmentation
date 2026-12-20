import os, cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor

DATA = "/kaggle/input/databases/aldiyarrakhmetov/database/data"
OUT = "/kaggle/temp/data"          # scratch space, not saved as notebook output

def fix(job):
    src, dst = job
    m = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    m[m == 6] = 255
    cv2.imwrite(dst, m)

for s in ["train", "valid", "test"]:
    os.makedirs(f"{OUT}/{s}/masks", exist_ok=True)
    if not os.path.exists(f"{OUT}/{s}/images"):
        os.symlink(f"{DATA}/{s}/images", f"{OUT}/{s}/images")   # link instead of copying 9 GB
    names = os.listdir(f"{DATA}/{s}/masks")
    jobs = [(f"{DATA}/{s}/masks/{f}", f"{OUT}/{s}/masks/{f}") for f in names]
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(fix, jobs))
    print(s, len(names), "masks done")


yaml_text = f"""path: {OUT}
train: train/images
val: valid/images
test: test/images
masks_dir: masks

names:
  0: urban
  1: agriculture
  2: rangeland
  3: forest
  4: water
  5: barren
"""
open("/kaggle/working/data.yaml", "w").write(yaml_text)