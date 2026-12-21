
import os
import cv2
import torch
import numpy as np
import albumentations as A
import segmentation_models_pytorch as smp

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


# settings
SCRIPT_DIR = Path(__file__).resolve().parent
DATA = SCRIPT_DIR.parent / "data"
OUTPUT = SCRIPT_DIR / "deeplabv3_results"

BEST = OUTPUT / "deeplabv3_best.pth"
CKPT = OUTPUT / "deeplabv3_last.pth"

NUM_CLASSES = 7
IGNORE = 6
BATCH = 4
EPOCHS = 15
LR = 1e-4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

NAMES = ["urban", "agriculture", "rangeland", "forest", "water", "barren"]

if DEVICE == "cuda":
    torch.backends.cudnn.benchmark = True


# data
class SegDataset(Dataset):
    def __init__(self, root, aug=None):
        self.img_dir = root / "images"
        self.mask_dir = root / "masks"
        self.files = sorted(os.listdir(self.img_dir))
        self.aug = aug

        if not self.files:
            raise ValueError(f"No images found in {self.img_dir}")

        missing = [f for f in self.files if not (self.mask_dir / f).exists()]
        if missing:
            raise ValueError(f"Missing masks for {len(missing)} images")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]

        img = cv2.imread(str(self.img_dir / f))
        mask = cv2.imread(str(self.mask_dir / f), cv2.IMREAD_UNCHANGED)

        if img is None or mask is None:
            raise ValueError(f"Could not read {f}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if mask.ndim != 2 or img.shape[:2] != mask.shape[:2]:
            raise ValueError(f"Invalid image or mask: {f}")

        if self.aug:
            out = self.aug(image=img, mask=mask)
            img, mask = out["image"], out["mask"]

        img = (img.astype(np.float32) / 255.0 - MEAN) / STD
        img = torch.from_numpy(img.transpose(2, 0, 1).copy()).float()
        mask = torch.from_numpy(mask.astype(np.int64).copy()).long()

        return img, mask


train_aug = A.Compose([
    A.HorizontalFlip(),
    A.VerticalFlip(),
    A.RandomRotate90()
])


# model and loss
model = smp.DeepLabV3Plus(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=NUM_CLASSES
).to(DEVICE)

dice = smp.losses.DiceLoss(
    mode="multiclass",
    ignore_index=IGNORE,
    from_logits=True
)

ce = torch.nn.CrossEntropyLoss(ignore_index=IGNORE)


def loss_fn(logits, y):
    return dice(logits, y) + ce(logits, y)


opt = torch.optim.Adam(model.parameters(), lr=LR)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=DEVICE == "cuda"
)


# metrics
def metrics(conf):
    tp = np.diag(conf[:, :IGNORE]).astype(np.float64)
    fp = conf[:, :IGNORE].sum(0) - tp
    fn = conf.sum(1) - tp

    iou = tp / np.maximum(tp + fp + fn, 1)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)

    present = conf.sum(1) > 0

    return {
        "iou": iou,
        "f1": f1,
        "miou": iou[present].mean() if present.any() else 0,
        "mf1": f1[present].mean() if present.any() else 0,
        "acc": tp.sum() / max(conf.sum(), 1)
    }


# evaluation
def evaluate(dl):
    model.eval()
    loss_sum = 0
    conf = np.zeros((IGNORE, NUM_CLASSES), dtype=np.int64)

    with torch.no_grad():
        for x, y in tqdm(dl, desc="evaluating"):
            x, y = x.to(DEVICE), y.to(DEVICE)

            with torch.autocast(
                device_type=DEVICE,
                enabled=DEVICE == "cuda"
            ):
                logits = model(x)
                loss = loss_fn(logits, y)

            loss_sum += loss.item()

            pred = logits.argmax(1)
            valid = y != IGNORE

            idx = y[valid] * NUM_CLASSES + pred[valid]

            conf += torch.bincount(
                idx,
                minlength=IGNORE * NUM_CLASSES
            ).reshape(IGNORE, NUM_CLASSES).cpu().numpy()

    return loss_sum / len(dl), metrics(conf)


# training
def main():
    os.makedirs(OUTPUT, exist_ok=True)

    print("device:", DEVICE)

    if DEVICE == "cuda":
        print("gpu:", torch.cuda.get_device_name(0))

    train_dl = DataLoader(
        SegDataset(DATA / "train", train_aug),
        batch_size=BATCH,
        shuffle=True,
        num_workers=0,
        pin_memory=DEVICE == "cuda"
    )

    val_dl = DataLoader(
        SegDataset(DATA / "valid"),
        batch_size=BATCH,
        num_workers=0,
        pin_memory=DEVICE == "cuda"
    )

    test_dl = DataLoader(
        SegDataset(DATA / "test"),
        batch_size=BATCH,
        num_workers=0
    )

    start_epoch = 0
    best_iou = 0.0

    if os.path.exists(CKPT):
        ck = torch.load(CKPT, map_location=DEVICE, weights_only=True)

        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])

        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])

        start_epoch = ck["epoch"] + 1
        best_iou = ck["best_iou"]

        print("resumed from epoch", start_epoch)

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        train_loss = 0

        for x, y in tqdm(train_dl, desc=f"epoch {epoch + 1}"):
            x, y = x.to(DEVICE), y.to(DEVICE)

            opt.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=DEVICE,
                enabled=DEVICE == "cuda"
            ):
                logits = model(x)
                loss = loss_fn(logits, y)

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            train_loss += loss.item()

        val_loss, m = evaluate(val_dl)

        print(
            f"epoch {epoch + 1}: "
            f"train {train_loss / len(train_dl):.4f} | "
            f"val {val_loss:.4f} | "
            f"mIoU {m['miou']:.4f} | "
            f"mF1 {m['mf1']:.4f} | "
            f"acc {m['acc']:.4f}"
        )

        print("IoU:", np.round(m["iou"], 3))
        print("F1:", np.round(m["f1"], 3))

        if m["miou"] > best_iou or not BEST.exists():
            best_iou = m["miou"]
            torch.save(model.state_dict(), BEST)

        torch.save({
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_iou": best_iou
        }, CKPT)

    if not BEST.exists():
        raise FileNotFoundError("Best model checkpoint was not created")

    # final test
    model.load_state_dict(
        torch.load(BEST, map_location=DEVICE, weights_only=True)
    )

    test_loss, m = evaluate(test_dl)

    print(f"test loss: {test_loss:.4f}")
    print(f"test mIoU: {m['miou']:.4f}")
    print(f"test mF1: {m['mf1']:.4f}")
    print(f"test acc: {m['acc']:.4f}")

    for name, i, f in zip(NAMES, m["iou"], m["f1"]):
        print(f"{name}: IoU {i:.3f} | F1 {f:.3f}")


if __name__ == "__main__":
    main()
