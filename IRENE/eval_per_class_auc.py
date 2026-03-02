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
DISEASES=['COPD','Bronchiectasis','Pneumothorax','Pneumonia','ILD','Tuberculosis','Lung cancer','Pleural effusion']
class DS(Dataset):
    def __init__(self,pkl,img,tx): self.d=pickle.load(open(pkl,'rb')); self.k=list(self.d.keys()); self.img=img; self.tx=tx
    def __len__(self): return len(self.k)
    def __getitem__(self,i):
        k=self.k[i]; r=self.d[k]; im=self.tx(Image.open(os.path.join(self.img,f"{k}.png")).convert('RGB'))
        return im, torch.tensor(np.asarray(r['label'],np.float32)), torch.tensor(np.asarray(r['pdesc'],np.float32)), torch.tensor(np.asarray(r['bics'],np.float32)), torch.tensor(np.asarray(r['bts'],np.float32))
@torch.no_grad()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--val_pkl',required=True); p.add_argument('--img_dir',required=True); p.add_argument('--ckpt',required=True); p.add_argument('--out_csv',required=True); p.add_argument('--batch_size',type=int,default=16); p.add_argument('--num_workers',type=int,default=2); a=p.parse_args()
    tx=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor()]); ds=DS(a.val_pkl,a.img_dir,tx); dl=DataLoader(ds,batch_size=a.batch_size,shuffle=False,num_workers=a.num_workers,pin_memory=True)
    m=IRENE(CONFIGS['IRENE'],224,zero_head=True,num_classes=int(ds[0][1].shape[0])).cuda() if torch.cuda.is_available() else IRENE(CONFIGS['IRENE'],224,zero_head=True,num_classes=int(ds[0][1].shape[0]))
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); m=m.to(dev); ck=torch.load(a.ckpt,map_location='cpu'); sd=ck.get('model') or ck.get('model_state_dict') or ck; m.load_state_dict(sd,strict=False); m.eval(); ys=[];ps=[]
    for im,y,cc,demo,lab in dl:
        im,y,cc,demo,lab=im.to(dev),y.to(dev),cc.to(dev).float(),demo.to(dev).float(),lab.to(dev).float(); cc=cc.view(-1,40,cc.shape[-1]); demo=demo.view(-1,1,demo.shape[-1]); lab=lab.view(-1,lab.shape[-1],1)
        sex=demo[:,:,1].view(-1,1,1); age=demo[:,:,0].view(-1,1,1); logits,_,_=m(im,cc,lab,sex,age); ys.append(y.cpu()); ps.append(torch.sigmoid(logits).cpu())
    y=torch.cat(ys).numpy(); p_=torch.cat(ps).numpy(); rows=[]; aucs=[]
    for i in range(y.shape[1]):
        auc=float('nan') if len(np.unique(y[:,i]))<2 else float(roc_auc_score(y[:,i],p_[:,i]));
        if np.isfinite(auc): aucs.append(auc)
        rows.append({'class_idx':i,'disease':DISEASES[i] if i<len(DISEASES) else f'Class_{i+1}','auc':auc})
    rows.append({'class_idx':'mean','disease':'Mean AUC','auc':float(np.mean(aucs)) if aucs else float('nan')})
    Path(a.out_csv).parent.mkdir(parents=True,exist_ok=True)
    with open(a.out_csv,'w',newline='') as f: w=csv.DictWriter(f,fieldnames=['class_idx','disease','auc']); w.writeheader(); w.writerows(rows)
if __name__=='__main__': main()
