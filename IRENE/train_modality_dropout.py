from __future__ import annotations
import argparse, csv, os, pickle, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from models.modeling_irene import IRENE, CONFIGS

TK_LIM = 40


def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


class VQARadDataset(Dataset):
    def __init__(self, pkl_path: str, img_dir: str, tx):
        with open(pkl_path, 'rb') as f:
            self.data = pickle.load(f)
        self.keys = list(self.data.keys())
        self.img_dir = img_dir
        self.tx = tx

    def __len__(self): return len(self.keys)

    def __getitem__(self, i):
        k = self.keys[i]
        row = self.data[k]
        img = Image.open(os.path.join(self.img_dir, f"{k}.png")).convert('RGB')
        img = self.tx(img)
        cc = np.asarray(row['pdesc'], dtype=np.float32)
        if cc.ndim == 3: cc = cc[0]
        if cc.shape[0] < TK_LIM:
            cc = np.concatenate([cc, np.zeros((TK_LIM-cc.shape[0], cc.shape[1]), np.float32)], axis=0)
        cc = cc[:TK_LIM]
        return (
            img,
            torch.tensor(np.asarray(row['label'], dtype=np.float32)),
            torch.tensor(cc),
            torch.tensor(np.asarray(row['bics'], dtype=np.float32)),
            torch.tensor(np.asarray(row['bts'], dtype=np.float32)),
        )


def mean_auroc(y_true, y_prob):
    yt, yp = y_true.cpu().numpy(), y_prob.cpu().numpy()
    aucs = []
    for c in range(yt.shape[1]):
        if len(np.unique(yt[:, c])) > 1:
            aucs.append(roc_auc_score(yt[:, c], yp[:, c]))
    return float(np.mean(aucs)) if aucs else float('nan')


def run(args):
    seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tx = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])

    tr = VQARadDataset(args.train_pkl, args.img_dir, tx)
    va = VQARadDataset(args.val_pkl, args.img_dir, tx)
    if args.max_train: tr.keys = tr.keys[:args.max_train]
    if args.max_val: va.keys = va.keys[:args.max_val]

    trl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(va, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = IRENE(CONFIGS['IRENE'], 224, zero_head=True, num_classes=8).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    bce = nn.BCEWithLogitsLoss()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for ep in range(1, args.epochs + 1):
        model.train(); tr_losses = []
        for img, y, cc, demo, lab in trl:
            img, y, cc, demo, lab = img.to(device), y.to(device), cc.to(device), demo.to(device), lab.to(device)
            sex = demo[:, 1].view(-1, 1, 1)
            age = demo[:, 0].view(-1, 1, 1)
            lab = lab.view(-1, lab.shape[-1], 1)

            b = img.size(0)
            keep_i = (torch.rand(b, 1, 1, 1, device=device) > args.drop_p).float()
            keep_t = (torch.rand(b, 1, 1, device=device) > args.drop_p).float()
            img = img * keep_i
            cc = cc * keep_t
            if args.drop_struct:
                keep_s = (torch.rand(b, 1, 1, device=device) > args.drop_p).float()
                sex, age, lab = sex * keep_s, age * keep_s, lab * keep_s

            logits, _, _ = model(img, cc, lab, sex, age)
            loss = bce(logits, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tr_losses.append(loss.item())

        model.eval(); val_losses = []; ys=[]; ps=[]
        with torch.no_grad():
            for img, y, cc, demo, lab in val_loader:
                img, y, cc, demo, lab = img.to(device), y.to(device), cc.to(device), demo.to(device), lab.to(device)
                sex = demo[:, 1].view(-1, 1, 1)
                age = demo[:, 0].view(-1, 1, 1)
                lab = lab.view(-1, lab.shape[-1], 1)
                logits, _, _ = model(img, cc, lab, sex, age)
                val_losses.append(bce(logits, y).item())
                ys.append(y); ps.append(torch.sigmoid(logits))
        ycat, pcat = torch.cat(ys), torch.cat(ps)
        row = {
            'epoch': ep,
            'train_loss': float(np.mean(tr_losses)),
            'val_loss': float(np.mean(val_losses)),
            'val_auc': mean_auroc(ycat, pcat),
            'drop_p': args.drop_p,
        }
        rows.append(row)
        print(row)

    with open(out_dir / 'metrics.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    summary_path = Path(args.summary_csv)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['technique','epochs','max_train','max_val','best_val_auc','last_val_loss'])
        w.writeheader()
        w.writerow({
            'technique': 'modality_dropout',
            'epochs': args.epochs,
            'max_train': args.max_train,
            'max_val': args.max_val,
            'best_val_auc': max(r['val_auc'] for r in rows),
            'last_val_loss': rows[-1]['val_loss'],
        })


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--train_pkl', required=True)
    p.add_argument('--val_pkl', required=True)
    p.add_argument('--img_dir', required=True)
    p.add_argument('--out_dir', required=True)
    p.add_argument('--summary_csv', required=True)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--batch_size', type=int, default=8)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--drop_p', type=float, default=0.3)
    p.add_argument('--drop_struct', action='store_true')
    p.add_argument('--max_train', type=int, default=128)
    p.add_argument('--max_val', type=int, default=128)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    run(p.parse_args())
