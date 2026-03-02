from __future__ import print_function, division
import argparse, csv, os, pickle
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from models.modeling_irene import IRENE, CONFIGS

DISEASES = ['COPD','Bronchiectasis','Pneumothorax','Pneumonia','ILD','Tuberculosis','Lung cancer','Pleural effusion']

class IreneDataset(Dataset):
    def __init__(self,pkl_path,img_dir,transform=None):
        self.mm_data=pickle.load(open(pkl_path,'rb')); self.keys=list(self.mm_data.keys()); self.img_dir=img_dir; self.transform=transform
    def __len__(self): return len(self.keys)
    def __getitem__(self,idx):
        k=self.keys[idx]; img=Image.open(os.path.join(self.img_dir,f"{k}.png")).convert('RGB'); row=self.mm_data[k]
        if self.transform: img=self.transform(img)
        return img, torch.tensor(np.asarray(row['label'],np.float32)), torch.tensor(np.asarray(row['pdesc'],np.float32)), torch.tensor(np.asarray(row['bics'],np.float32)), torch.tensor(np.asarray(row['bts'],np.float32))

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--val_pkl',required=True); ap.add_argument('--img_dir',required=True); ap.add_argument('--ckpt',required=True); ap.add_argument('--out_csv',required=True); ap.add_argument('--batch_size',type=int,default=16); ap.add_argument('--num_workers',type=int,default=2); a=ap.parse_args()
    tx=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor()]); ds=IreneDataset(a.val_pkl,a.img_dir,tx)
    dl=DataLoader(ds,batch_size=a.batch_size,shuffle=False,num_workers=a.num_workers,pin_memory=True)
    num_classes=int(ds[0][1].shape[0]); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    m=IRENE(CONFIGS['IRENE'],224,zero_head=True,num_classes=num_classes).to(dev)
    ck=torch.load(a.ckpt,map_location='cpu'); sd=ck.get('model') or ck.get('model_state_dict') or ck; m.load_state_dict(sd,strict=False); m.eval()
    ys=[]; ps=[]
    for img,y,cc,demo,lab in dl:
        img,y,cc,demo,lab=img.to(dev),y.to(dev),cc.to(dev).float(),demo.to(dev).float(),lab.to(dev).float()
        cc=cc.view(-1,40,cc.shape[-1]); demo=demo.view(-1,1,demo.shape[-1]); lab=lab.view(-1,lab.shape[-1],1); sex=demo[:,:,1].view(-1,1,1); age=demo[:,:,0].view(-1,1,1)
        logits,_,_=m(img,cc,lab,sex,age); ys.append(y.cpu()); ps.append(torch.sigmoid(logits).cpu())
    y=torch.cat(ys).numpy(); p=torch.cat(ps).numpy(); rows=[]; aucs=[]
    for i in range(num_classes):
        name=DISEASES[i] if i<len(DISEASES) else f'Class_{i+1}'; col=y[:,i]
        auc=float('nan') if len(np.unique(col))<2 else float(roc_auc_score(col,p[:,i]))
        if np.isfinite(auc): aucs.append(auc)
        rows.append({'class_idx':i,'disease':name,'auc':auc})
    rows.append({'class_idx':'mean','disease':'Mean AUC','auc':float(np.mean(aucs)) if aucs else float('nan')})
    Path(a.out_csv).parent.mkdir(parents=True,exist_ok=True)
    with open(a.out_csv,'w',newline='') as f: w=csv.DictWriter(f,fieldnames=['class_idx','disease','auc']); w.writeheader(); w.writerows(rows)
    print(a.out_csv)

if __name__=='__main__': main()
