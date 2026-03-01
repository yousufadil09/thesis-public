from __future__ import print_function, division
import argparse
import csv
import os
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from models.modeling_irene import IRENE, CONFIGS

DISEASES = [
    'COPD', 'Bronchiectasis', 'Pneumothorax', 'Pneumonia',
    'ILD', 'Tuberculosis', 'Lung cancer', 'Pleural effusion'
]


class IreneDataset(Dataset):
    def __init__(self, pkl_path, img_dir, transform=None):
        with open(pkl_path, 'rb') as f:
            self.mm_data = pickle.load(f)
        self.keys = list(self.mm_data.keys())
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        k = self.keys[idx]
        img_path = os.path.join(self.img_dir, f"{k}.png")
        img = Image.open(img_path).convert('RGB')

        row = self.mm_data[k]
        label = np.asarray(row['label'], dtype=np.float32)
        cc = np.asarray(row['pdesc'], dtype=np.float32)
        demo = np.asarray(row['bics'], dtype=np.float32)
        lab = np.asarray(row['bts'], dtype=np.float32)

        if self.transform:
            img = self.transform(img)

        return img, torch.from_numpy(label), torch.from_numpy(cc), torch.from_numpy(demo), torch.from_numpy(lab)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--val_pkl', required=True)
    ap.add_argument('--img_dir', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--batch_size', type=int, default=16)
    ap.add_argument('--num_workers', type=int, default=2)
    args = ap.parse_args()

    tx = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    ds = IreneDataset(args.val_pkl, args.img_dir, tx)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    sample = ds[0]
    num_classes = int(sample[1].shape[0])

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = IRENE(CONFIGS['IRENE'], 224, zero_head=True, num_classes=num_classes).to(device)

    ckpt = torch.load(args.ckpt, map_location='cpu')
    if 'model' in ckpt:
        model.load_state_dict(ckpt['model'], strict=False)
    elif 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'], strict=False)
    else:
        # fallback if raw state_dict
        model.load_state_dict(ckpt, strict=False)

    model.eval()

    ys, ps = [], []
    for imgs, labels, cc, demo, lab in dl:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        cc = cc.view(-1, 40, cc.shape[-1]).to(device, non_blocking=True).float()
        demo = demo.view(-1, 1, demo.shape[-1]).to(device, non_blocking=True).float()
        lab = lab.view(-1, lab.shape[-1], 1).to(device, non_blocking=True).float()
        sex = demo[:, :, 1].view(-1, 1, 1)
        age = demo[:, :, 0].view(-1, 1, 1)

        logits, _, _ = model(imgs, cc, lab, sex, age)
        probs = torch.sigmoid(logits)

        ys.append(labels.cpu())
        ps.append(probs.cpu())

    y = torch.cat(ys, dim=0).numpy()
    p = torch.cat(ps, dim=0).numpy()

    rows = []
    aucs = []
    for i in range(num_classes):
        name = DISEASES[i] if i < len(DISEASES) else f'Class_{i+1}'
        col = y[:, i]
        if len(np.unique(col)) < 2:
            auc = float('nan')
        else:
            auc = float(roc_auc_score(col, p[:, i]))
            aucs.append(auc)
        rows.append({'class_idx': i, 'disease': name, 'auc': auc})

    mean_auc = float(np.mean(aucs)) if aucs else float('nan')
    rows.append({'class_idx': 'mean', 'disease': 'Mean AUC', 'auc': mean_auc})

    outp = Path(args.out_csv)
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['class_idx', 'disease', 'auc'])
        w.writeheader()
        w.writerows(rows)

    print(f'Wrote {args.out_csv} (mean_auc={mean_auc:.4f})')


if __name__ == '__main__':
    main()
