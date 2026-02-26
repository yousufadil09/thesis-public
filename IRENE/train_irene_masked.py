import os
import argparse
import pickle

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import roc_auc_score

from models.modeling_irene import IRENE, CONFIGS
from masked_modality import IRENE_MaskedModality

TK_LIM = 40


class Category1Dataset(Dataset):
    def __init__(self, pkl_file, img_dir, transform=None):
        print(f"Loading dataset from {pkl_file}...")
        with open(pkl_file, 'rb') as f:
            self.data = pickle.load(f)
        self.keys = list(self.data.keys())
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        key = self.keys[idx]
        item = self.data[key]

        img_path = os.path.join(self.img_dir, f"{key}.png")
        try:
            img = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            img = Image.new('RGB', (224, 224))

        if self.transform:
            img = self.transform(img)

        pdesc = np.asarray(item['pdesc'], dtype=np.float32)
        if pdesc.ndim == 3 and pdesc.shape[0] == 1:
            pdesc = pdesc[0]
        if pdesc.ndim != 2:
            pdesc = pdesc.reshape(-1, 768)

        if pdesc.shape[0] < TK_LIM:
            pad = np.zeros((TK_LIM - pdesc.shape[0], pdesc.shape[1]), dtype=np.float32)
            pdesc = np.vstack((pdesc, pad))
        elif pdesc.shape[0] > TK_LIM:
            pdesc = pdesc[:TK_LIM, :]

        cc = torch.tensor(pdesc, dtype=torch.float32)
        label = torch.tensor(item['label'], dtype=torch.float32)
        demo = torch.tensor(item['bics'], dtype=torch.float32)
        lab = torch.tensor(item['bts'], dtype=torch.float32)

        return img, label, cc, lab, demo


def compute_auroc(y_true, y_prob):
    y_true = y_true.cpu().numpy()
    y_prob = y_prob.cpu().numpy()
    n_classes = y_true.shape[1]
    aucs = []
    for i in range(n_classes):
        col = y_true[:, i]
        if len(np.unique(col)) < 2:
            continue
        aucs.append(roc_auc_score(col, y_prob[:, i]))
    if not aucs:
        return float('nan')
    return float(np.mean(aucs))


@torch.no_grad()
def evaluate(model, loader, device, use_amp=False, drop_struct=False):
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    losses = []
    all_gt, all_pr = [], []

    for imgs, labels, cc, lab, demo in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        cc = cc.to(device)
        lab = lab.to(device)
        demo = demo.to(device)

        if drop_struct:
            age, sex, lab_input = None, None, None
        else:
            age = demo[:, 0].view(-1, 1, 1)
            sex = demo[:, 1].view(-1, 1, 1)
            lab_input = lab.view(-1, 92, 1)

        with autocast(enabled=use_amp):
            logits, _, _ = model(imgs, cc, lab_input, sex, age)
            loss = criterion(logits, labels)
            probs = torch.sigmoid(logits)

        losses.append(loss.item())
        all_gt.append(labels.detach())
        all_pr.append(probs.detach())

    gt = torch.cat(all_gt, dim=0)
    pr = torch.cat(all_pr, dim=0)
    return float(np.mean(losses)), compute_auroc(gt, pr)


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = args.amp and device.type == 'cuda'
    print(f"Using device: {device}")

    num_classes = args.num_classes
    config = CONFIGS['IRENE']

    model = IRENE(config, img_size=args.img_size, zero_head=True, num_classes=num_classes).to(device)
    masking_module = IRENE_MaskedModality(d_model=config.hidden_size).to(device)

    params = list(model.parameters()) + list(masking_module.parameters())
    if args.optimizer == 'adamw':
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)

    criterion = nn.BCEWithLogitsLoss()
    scaler = GradScaler(enabled=use_amp)

    train_transforms = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    dataset = Category1Dataset(args.pkl_file, args.img_dir, train_transforms)
    if args.max_samples is not None:
        dataset.keys = dataset.keys[:args.max_samples]

    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)

    val_loader = None
    if args.val_pkl_file and args.val_img_dir:
        val_dataset = Category1Dataset(args.val_pkl_file, args.val_img_dir, train_transforms)
        if args.max_val_samples is not None:
            val_dataset.keys = val_dataset.keys[:args.max_val_samples]
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    print(f"Starting training for {args.epochs} epochs...")
    print('--- Active Modalities ---')
    print(' [x] Image (224x224)')
    print(' [x] Text (ClinicalBERT Embeddings)')
    if args.drop_struct:
        print(' [ ] Structured Data (Age, Sex, 92 Lab Features) [DROPPED]')
    else:
        print(' [x] Structured Data (Age, Sex, 92 Lab Features)')
    print('-------------------------')

    optimizer.zero_grad(set_to_none=True)

    metrics_rows = []

    for epoch in range(args.epochs):
        model.train()
        masking_module.train()

        running_loss = 0.0
        mask_prob = min(0.5, 0.3 + (epoch / max(1, args.epochs)) * 0.2)
        print(f"Epoch {epoch + 1}: Mask Probability = {mask_prob:.2f}")

        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{args.epochs}")

        for i, (imgs, labels, cc, lab, demo) in enumerate(pbar):
            imgs = imgs.to(device)
            labels = labels.to(device)
            cc = cc.to(device)
            lab = lab.to(device)
            demo = demo.to(device)

            if args.drop_struct:
                age, sex, lab_input = None, None, None
            else:
                age = demo[:, 0].view(-1, 1, 1)
                sex = demo[:, 1].view(-1, 1, 1)
                lab_input = lab.view(-1, 92, 1)

            batch_size = imgs.shape[0]
            dummy_i = torch.zeros(batch_size, 1, config.hidden_size, device=device)
            dummy_t = torch.zeros(batch_size, 1, config.hidden_size, device=device)
            with torch.no_grad():
                _, _, mask_i, mask_t = masking_module.apply_modality_masking(dummy_i, dummy_t, mask_prob)

            with autocast(enabled=use_amp):
                logits, _, _ = model(imgs, cc, lab_input, sex, age, mask_I=mask_i, mask_T=mask_t)
                loss = criterion(logits, labels)
                loss = loss / args.grad_accum

            scaler.scale(loss).backward()

            if (i + 1) % args.grad_accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += loss.item() * args.grad_accum
            pbar.set_postfix({'loss': running_loss / (i + 1)})

        epoch_loss = running_loss / max(1, len(dataloader))
        if val_loader is not None:
            val_loss, val_auc = evaluate(model, val_loader, device, use_amp=use_amp, drop_struct=args.drop_struct)
            print(f"Epoch {epoch + 1} finished. train_loss={epoch_loss:.4f} val_loss={val_loss:.4f} val_auc={val_auc:.4f}")
        else:
            val_loss, val_auc = float('nan'), float('nan')
            print(f"Epoch {epoch + 1} finished. Avg Loss: {epoch_loss:.4f}")

        save_path = os.path.join(args.save_dir, f"irene_masked_epoch_{epoch + 1}.pth")
        torch.save({
            'model_state_dict': model.state_dict(),
            'masking_module_state_dict': masking_module.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': epoch,
            'train_loss': epoch_loss,
            'val_loss': val_loss,
            'val_auc': val_auc,
        }, save_path)
        print(f"Saved checkpoint to {save_path}")

        metrics_rows.append({
            'epoch': epoch + 1,
            'train_loss': epoch_loss,
            'val_loss': val_loss,
            'val_auc': val_auc,
            'mask_prob': mask_prob,
        })

    if metrics_rows:
        import csv
        metrics_path = os.path.join(args.save_dir, 'metrics.csv')
        with open(metrics_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'val_loss', 'val_auc', 'mask_prob'])
            writer.writeheader()
            writer.writerows(metrics_rows)
        print(f"Saved metrics to {metrics_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl_file', type=str, required=True, help='Path to processed pickle file')
    parser.add_argument('--img_dir', type=str, required=True, help='Directory containing images')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Directory to save checkpoints')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=3e-5)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--num_classes', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--drop_struct', action='store_true', help='Drop structured data from model input')
    parser.add_argument('--grad_accum', type=int, default=1, help='Gradient accumulation steps')
    parser.add_argument('--img_size', type=int, default=224, help='Image size')
    parser.add_argument('--optimizer', type=str, default='adamw', choices=['adamw', 'sgd'])
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--amp', action='store_true', help='Enable mixed precision on CUDA')
    parser.add_argument('--max_samples', type=int, default=None, help='Optional cap for quick smoke runs')
    parser.add_argument('--val_pkl_file', type=str, default=None, help='Optional validation pickle file')
    parser.add_argument('--val_img_dir', type=str, default=None, help='Optional validation image directory')
    parser.add_argument('--max_val_samples', type=int, default=None, help='Optional cap for quick val runs')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    train(args)
