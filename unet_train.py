import os, cv2, torch, numpy as np
import albumentations as A
import segmentation_models_pytorch as smp
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from google.colab import drive

drive.mount('/content/drive')

# ---------- settings ----------
DATA = "/content/data"
CKPT = "/content/drive/MyDrive/POV Project/unet_last.pth"   # on Drive so it survives disconnects
BEST = "/content/drive/MyDrive/POV Porject/unet_best.pth"
NUM_CLASSES = 7
IGNORE = 6                    # unknown + padding
BATCH = 16
EPOCHS = 15
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ---------- data ----------
class SegDataset(Dataset):
    def __init__(self, root, aug=None):
        self.img_dir, self.mask_dir = f"{root}/images", f"{root}/masks"
        self.files = sorted(os.listdir(self.img_dir))
        self.aug = aug
    def __len__(self):
        return len(self.files)
    def __getitem__(self, i):
        f = self.files[i]
        img = cv2.cvtColor(cv2.imread(f"{self.img_dir}/{f}"), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(f"{self.mask_dir}/{f}", cv2.IMREAD_UNCHANGED)   # class IDs 0-6
        if self.aug:
            out = self.aug(image=img, mask=mask)
            img, mask = out["image"], out["mask"]
        img = (img.astype(np.float32) / 255.0 - MEAN) / STD
        img = torch.from_numpy(img.transpose(2, 0, 1))
        mask = torch.from_numpy(mask.astype(np.int64))
        return img, mask

train_aug = A.Compose([A.HorizontalFlip(), A.VerticalFlip(), A.RandomRotate90()])

train_dl = DataLoader(SegDataset(f"{DATA}/train", train_aug), batch_size=BATCH,
                      shuffle=True, num_workers=2, pin_memory=True)
val_dl = DataLoader(SegDataset(f"{DATA}/valid"), batch_size=BATCH,
                    num_workers=2, pin_memory=True)

# ---------- model, loss, optimizer ----------
model = smp.Unet("resnet34", encoder_weights="imagenet",
                 in_channels=3, classes=NUM_CLASSES).to(DEVICE)

dice = smp.losses.DiceLoss("multiclass", ignore_index=IGNORE, from_logits=True)
ce = torch.nn.CrossEntropyLoss(ignore_index=IGNORE)
def loss_fn(logits, y):
    return dice(logits, y) + ce(logits, y)

opt = torch.optim.Adam(model.parameters(), lr=LR)
scaler = torch.cuda.amp.GradScaler(enabled=DEVICE == "cuda")

# ---------- resume if a checkpoint exists ----------
start_epoch, best_iou = 0, 0.0
if os.path.exists(CKPT):
    ck = torch.load(CKPT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
    start_epoch, best_iou = ck["epoch"] + 1, ck["best_iou"]
    print(f"resumed from epoch {start_epoch}")

# ---------- metric ----------
def metrics(conf):
    tp = np.diag(conf).astype(np.float64)
    fp = conf.sum(0) - tp
    fn = conf.sum(1) - tp
    iou = tp / np.maximum(tp + fp + fn, 1)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    present = conf.sum(1) > 0                      # classes that exist in the ground truth
    return {"iou": iou, "f1": f1,
            "miou": iou[present].mean(), "mf1": f1[present].mean(),
            "acc": tp.sum() / conf.sum()}

def evaluate(dl):
    model.eval(); loss_sum = 0
    conf = np.zeros((IGNORE, IGNORE), dtype=np.int64)       # classes 0-5
    with torch.no_grad():
        for x, y in dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            loss_sum += loss_fn(logits, y).item()
            pred = logits.argmax(1)
            valid = y != IGNORE
            idx = y[valid] * IGNORE + pred[valid].clamp(max=IGNORE - 1)
            conf += torch.bincount(idx, minlength=IGNORE**2).reshape(IGNORE, IGNORE).cpu().numpy()
    return loss_sum / len(dl), metrics(conf)

# ---------- training loop ----------
for epoch in range(start_epoch, EPOCHS):
    model.train(); train_loss = 0
    for x, y in tqdm(train_dl, desc=f"epoch {epoch}"):
        x, y = x.to(DEVICE), y.to(DEVICE)
        with torch.autocast(device_type="cuda", enabled=DEVICE == "cuda"):
            loss = loss_fn(model(x), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update()
        train_loss += loss.item()

    val_loss, m = evaluate(val_dl)
    print(f"epoch {epoch}: train {train_loss/len(train_dl):.4f} | val {val_loss:.4f} | "
          f"mIoU {m['miou']:.4f} | mF1 {m['mf1']:.4f} | acc {m['acc']:.4f}")
    print("  IoU per class:", np.round(m["iou"], 3))
    print("  F1  per class:", np.round(m["f1"], 3))

    if m["miou"] > best_iou:
        best_iou = float(m["miou"])
        torch.save(model.state_dict(), BEST)          # best weights, for testing/inference

    torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
            "epoch": epoch, "best_iou": float(best_iou)}, CKPT)


test_dl = DataLoader(SegDataset(f"{DATA}/test"), batch_size=BATCH, num_workers=2)

model.load_state_dict(torch.load(BEST, map_location=DEVICE))
test_loss, m = evaluate(test_dl)
names = ["urban", "agriculture", "rangeland", "forest", "water", "barren"]
print(f"TEST  mIoU {m['miou']:.4f} | mF1 {m['mf1']:.4f} | acc {m['acc']:.4f}")
for n, i, f in zip(names, m["iou"], m["f1"]):
    print(f"  {n:12s} IoU {i:.3f}  F1 {f:.3f}")