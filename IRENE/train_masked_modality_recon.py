from __future__ import print_function, division
import argparse
import csv
import os
import pickle
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from torchvision import transforms
from PIL import Image
from sklearn.metrics import roc_auc_score

from models.modeling_irene import IRENE, CONFIGS


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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


def compute_auroc(y_true, y_prob):
    y_true = y_true.cpu().numpy()
    y_prob = y_prob.cpu().numpy()
    aucs = []
    for i in range(y_true.shape[1]):
        col = y_true[:, i]
        if len(np.unique(col)) < 2:
            continue
        aucs.append(roc_auc_score(col, y_prob[:, i]))
    return float(np.mean(aucs)) if aucs else float('nan')


class MaskedModalityAug(nn.Module):
    """Learnable absence tokens + reconstruction heads."""

    def __init__(self, text_dim=768, lab_dim=92):
        super().__init__()
        self.img_mask_token = nn.Parameter(torch.zeros(1, 3, 1, 1))
        self.text_mask_token = nn.Parameter(torch.zeros(1, 1, text_dim))
        self.lab_mask_token = nn.Parameter(torch.zeros(1, lab_dim, 1))
        self.age_mask_token = nn.Parameter(torch.zeros(1, 1, 1))
        self.sex_mask_token = nn.Parameter(torch.zeros(1, 1, 1))

        # pooled context dims: img(3) + text(768) + struct(94)
        ctx_dim = 3 + text_dim + (lab_dim + 2)
        self.rec_img = nn.Sequential(nn.Linear(ctx_dim, 64), nn.ReLU(), nn.Linear(64, 3))
        self.rec_txt = nn.Sequential(nn.Linear(ctx_dim, 256), nn.ReLU(), nn.Linear(256, text_dim))
        self.rec_str = nn.Sequential(nn.Linear(ctx_dim, 128), nn.ReLU(), nn.Linear(128, lab_dim + 2))

    def sample_masks(self, bsz, p, device):
        # 1 means masked
        m = (torch.rand(bsz, 3, device=device) < p).float()
        # ensure at least one modality masked per sample
        none_masked = (m.sum(dim=1) == 0)
        if none_masked.any():
            idx = torch.randint(0, 3, size=(int(none_masked.sum().item()),), device=device)
            m[none_masked] = 0.0
            m[none_masked, idx] = 1.0
        return m

    def apply(self, imgs, cc, lab, age, sex, p):
        bsz = imgs.size(0)
        device = imgs.device
        m = self.sample_masks(bsz, p, device)
        m_img, m_txt, m_str = m[:, 0], m[:, 1], m[:, 2]

        # originals for reconstruction targets (pooled)
        tgt_img = imgs.mean(dim=(-1, -2))
        tgt_txt = cc.mean(dim=1)
        tgt_str = torch.cat([age.view(bsz, 1), sex.view(bsz, 1), lab.squeeze(-1)], dim=1)

        # apply learnable absence tokens
        imgs_m = imgs * (1 - m_img.view(-1, 1, 1, 1)) + self.img_mask_token * m_img.view(-1, 1, 1, 1)
        cc_m = cc * (1 - m_txt.view(-1, 1, 1)) + self.text_mask_token * m_txt.view(-1, 1, 1)

        lab_tok = self.lab_mask_token.expand(bsz, -1, -1)
        age_tok = self.age_mask_token.expand(bsz, -1, -1)
        sex_tok = self.sex_mask_token.expand(bsz, -1, -1)
        lab_m = lab * (1 - m_str.view(-1, 1, 1)) + lab_tok * m_str.view(-1, 1, 1)
        age_m = age * (1 - m_str.view(-1, 1, 1)) + age_tok * m_str.view(-1, 1, 1)
        sex_m = sex * (1 - m_str.view(-1, 1, 1)) + sex_tok * m_str.view(-1, 1, 1)

        # reconstruction (only penalize masked modality)
        ctx = torch.cat([imgs_m.mean(dim=(-1, -2)), cc_m.mean(dim=1), torch.cat([age_m.view(bsz,1), sex_m.view(bsz,1), lab_m.squeeze(-1)], dim=1)], dim=1)
        pred_img = self.rec_img(ctx)
        pred_txt = self.rec_txt(ctx)
        pred_str = self.rec_str(ctx)

        li = F.mse_loss(pred_img, tgt_img, reduction='none').mean(dim=1) * m_img
        lt = F.mse_loss(pred_txt, tgt_txt, reduction='none').mean(dim=1) * m_txt
        ls = F.mse_loss(pred_str, tgt_str, reduction='none').mean(dim=1) * m_str

        denom = (m_img + m_txt + m_str).clamp_min(1.0)
        recon_loss = ((li + lt + ls) / denom).mean()

        mask_I = (1 - m_img).view(-1, 1, 1)
        mask_T = (1 - m_txt).view(-1, 1, 1)

        return imgs_m, cc_m, lab_m, age_m, sex_m, mask_I, mask_T, recon_loss


@torch.no_grad()
def evaluate(model, loader, device, use_amp=False):
    model.eval()
    all_gt, all_pr, losses = [], [], []

    for imgs, labels, cc, demo, lab in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        cc = cc.view(-1, 40, cc.shape[-1]).to(device, non_blocking=True).float()
        demo = demo.view(-1, 1, demo.shape[-1]).to(device, non_blocking=True).float()
        lab = lab.view(-1, lab.shape[-1], 1).to(device, non_blocking=True).float()
        sex = demo[:, :, 1].view(-1, 1, 1)
        age = demo[:, :, 0].view(-1, 1, 1)

        with autocast(device_type='cuda', enabled=use_amp and device.type == 'cuda'):
            loss = model(imgs, cc, lab, sex, age, labels)
            logits, _, _ = model(imgs, cc, lab, sex, age)
            probs = torch.sigmoid(logits)

        losses.append(loss.item())
        all_gt.append(labels.detach())
        all_pr.append(probs.detach())

    gt = torch.cat(all_gt, dim=0)
    pr = torch.cat(all_pr, dim=0)
    return float(np.mean(losses)), compute_auroc(gt, pr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train_pkl', required=True)
    ap.add_argument('--val_pkl', required=True)
    ap.add_argument('--img_dir', required=True)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--batch_size', type=int, default=12)
    ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--num_workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--mask_p', type=float, default=0.4)
    ap.add_argument('--recon_w', type=float, default=0.2)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--summary_csv', required=True)
    ap.add_argument('--amp', action='store_true')
    args = ap.parse_args()

    seed_everything(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tx = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    train_ds = IreneDataset(args.train_pkl, args.img_dir, tx)
    val_ds = IreneDataset(args.val_pkl, args.img_dir, tx)

    first = train_ds[0]
    num_classes = int(first[1].shape[0])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True

    scaler = GradScaler('cuda', enabled=args.amp and device.type == 'cuda')
    model = IRENE(CONFIGS['IRENE'], 224, zero_head=True, num_classes=num_classes).to(device)
    masker = MaskedModalityAug(text_dim=first[2].shape[-1], lab_dim=first[4].shape[-1]).to(device)

    optimizer = torch.optim.AdamW(list(model.parameters()) + list(masker.parameters()), lr=args.lr, weight_decay=0.01)

    best_auc = -1.0
    best_path = out_dir / 'best_model.pth'
    rows = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        masker.train()
        epoch_losses = []
        cls_losses = []
        rec_losses = []

        for imgs, labels, cc, demo, lab in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            cc = cc.view(-1, 40, cc.shape[-1]).to(device, non_blocking=True).float()
            demo = demo.view(-1, 1, demo.shape[-1]).to(device, non_blocking=True).float()
            lab = lab.view(-1, lab.shape[-1], 1).to(device, non_blocking=True).float()
            sex = demo[:, :, 1].view(-1, 1, 1)
            age = demo[:, :, 0].view(-1, 1, 1)

            imgs_m, cc_m, lab_m, age_m, sex_m, mask_I, mask_T, recon_loss = masker.apply(
                imgs, cc, lab, age, sex, p=args.mask_p
            )

            with autocast(device_type='cuda', enabled=args.amp and device.type == 'cuda'):
                cls_loss = model(imgs_m, cc_m, lab_m, sex_m, age_m, labels, mask_I=mask_I, mask_T=mask_T)
                loss = cls_loss + args.recon_w * recon_loss

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_losses.append(loss.item())
            cls_losses.append(cls_loss.item())
            rec_losses.append(recon_loss.item())

        train_loss = float(np.mean(epoch_losses))
        train_cls = float(np.mean(cls_losses))
        train_rec = float(np.mean(rec_losses))
        val_loss, val_auc = evaluate(model, val_loader, device, use_amp=args.amp)

        print(
            f"epoch={epoch:03d} train_loss={train_loss:.4f} train_cls={train_cls:.4f} "
            f"train_rec={train_rec:.4f} val_loss={val_loss:.4f} val_auc={val_auc:.4f}"
        )

        rows.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_cls_loss': train_cls,
            'train_rec_loss': train_rec,
            'val_loss': val_loss,
            'val_auc': val_auc,
            'mask_p': args.mask_p,
            'recon_w': args.recon_w,
        })

        if np.isfinite(val_auc) and val_auc > best_auc:
            best_auc = val_auc
            torch.save({'model': model.state_dict(), 'masker': masker.state_dict(), 'epoch': epoch, 'val_auc': val_auc}, best_path)

    with open(out_dir / 'metrics.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    with open(args.summary_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['technique','dataset','epochs','mask_p','recon_w','best_val_auc','last_val_loss','checkpoint'])
        w.writeheader()
        w.writerow({
            'technique': 'masked_modality_reconstruction',
            'dataset': Path(args.train_pkl).stem.replace('_train',''),
            'epochs': args.epochs,
            'mask_p': args.mask_p,
            'recon_w': args.recon_w,
            'best_val_auc': max(r['val_auc'] for r in rows),
            'last_val_loss': rows[-1]['val_loss'],
            'checkpoint': str(best_path),
        })

    print(f"Done. Best val_auc={best_auc:.4f}, checkpoint={best_path}")


if __name__ == '__main__':
    main()
