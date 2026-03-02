from __future__ import print_function, division
import argparse, csv, os, pickle, random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
from torchvision import transforms
from PIL import Image
from sklearn.metrics import roc_auc_score
from models.modeling_irene import IRENE, CONFIGS


def seed(s=42): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

class DS(Dataset):
    def __init__(self,pkl,img,tx): self.d=pickle.load(open(pkl,'rb')); self.k=list(self.d.keys()); self.img=img; self.tx=tx
    def __len__(self): return len(self.k)
    def __getitem__(self,i):
        k=self.k[i]; r=self.d[k]; im=self.tx(Image.open(os.path.join(self.img,f"{k}.png")).convert('RGB'))
        return im, torch.tensor(np.asarray(r['label'],np.float32)), torch.tensor(np.asarray(r['pdesc'],np.float32)), torch.tensor(np.asarray(r['bics'],np.float32)), torch.tensor(np.asarray(r['bts'],np.float32))

def mean_auc(y,p):
    y,p=y.cpu().numpy(),p.cpu().numpy(); z=[]
    for i in range(y.shape[1]):
        if len(np.unique(y[:,i]))>1: z.append(roc_auc_score(y[:,i],p[:,i]))
    return float(np.mean(z)) if z else float('nan')

@torch.no_grad()
def eval_model(m,dl,dev,use_amp=False):
    m.eval(); ys=[];ps=[];ls=[]
    for img,y,cc,demo,lab in dl:
        img,y,cc,demo,lab=img.to(dev),y.to(dev),cc.to(dev).float(),demo.to(dev).float(),lab.to(dev).float()
        cc=cc.view(-1,40,cc.shape[-1]); demo=demo.view(-1,1,demo.shape[-1]); lab=lab.view(-1,lab.shape[-1],1); sex=demo[:,:,1].view(-1,1,1); age=demo[:,:,0].view(-1,1,1)
        with autocast(device_type='cuda',enabled=use_amp and dev.type=='cuda'):
            loss=m(img,cc,lab,sex,age,y); logits,_,_=m(img,cc,lab,sex,age)
        ys.append(y); ps.append(torch.sigmoid(logits)); ls.append(loss.item())
    return float(np.mean(ls)), mean_auc(torch.cat(ys),torch.cat(ps))


def run(a):
    seed(a.seed); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tx=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor()])
    tr,va=DS(a.train_pkl,a.img_dir,tx),DS(a.val_pkl,a.img_dir,tx)
    trl=DataLoader(tr,batch_size=a.batch,shuffle=True,num_workers=a.num_workers,pin_memory=True)
    vl=DataLoader(va,batch_size=a.batch,shuffle=False,num_workers=a.num_workers,pin_memory=True)

    num_classes=int(tr[0][1].shape[0]); m=IRENE(CONFIGS['IRENE'],224,zero_head=True,num_classes=num_classes).to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=a.lr,weight_decay=0.01); sc=GradScaler('cuda',enabled=a.amp and dev.type=='cuda')

    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True); rows=[]; best=-1; bestp=out/'best_model.pth'
    for e in range(1,a.epochs+1):
        m.train(); tl=[]
        p=min(0.7, a.mask_p + (e-1)*0.02)
        for img,y,cc,demo,lab in trl:
            img,y,cc,demo,lab=img.to(dev),y.to(dev),cc.to(dev).float(),demo.to(dev).float(),lab.to(dev).float()
            cc=cc.view(-1,40,cc.shape[-1]); demo=demo.view(-1,1,demo.shape[-1]); lab=lab.view(-1,lab.shape[-1],1); sex=demo[:,:,1].view(-1,1,1); age=demo[:,:,0].view(-1,1,1)
            b=img.size(0)
            miss=(torch.rand(b,3,device=dev)<p).float()  # img,text,struct
            # HeMIS-style latent aggregation proxy: replace missing modality with average of available pooled stats
            img_pool=img.mean(dim=(-1,-2),keepdim=True)
            txt_pool=cc.mean(dim=1,keepdim=True)
            str_pool=torch.cat([age,sex,lab.mean(dim=1,keepdim=True)],dim=1).mean(dim=1,keepdim=True)

            img = img*(1-miss[:,0].view(-1,1,1,1)) + img_pool*miss[:,0].view(-1,1,1,1)
            cc  = cc*(1-miss[:,1].view(-1,1,1)) + txt_pool*miss[:,1].view(-1,1,1)
            if miss[:,2].sum()>0:
                lab = lab*(1-miss[:,2].view(-1,1,1)) + lab.mean(dim=1,keepdim=True)*miss[:,2].view(-1,1,1)
                age = age*(1-miss[:,2].view(-1,1,1)) + str_pool[:,:,0:1]*miss[:,2].view(-1,1,1)
                sex = sex*(1-miss[:,2].view(-1,1,1)) + str_pool[:,:,0:1]*miss[:,2].view(-1,1,1)

            with autocast(device_type='cuda',enabled=a.amp and dev.type=='cuda'):
                loss=m(img,cc,lab,sex,age,y)
            opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.step(opt); sc.update(); tl.append(loss.item())

        vloss,vauc=eval_model(m,vl,dev,use_amp=a.amp)
        row={'epoch':e,'train_loss':float(np.mean(tl)),'val_loss':vloss,'val_auc':vauc,'mask_p':p}; rows.append(row); print(row)
        if np.isfinite(vauc) and vauc>best: best=vauc; torch.save({'model':m.state_dict(),'epoch':e,'val_auc':vauc},bestp)

    with open(out/'metrics.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(a.summary_csv,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['technique','dataset','epochs','best_val_auc','last_val_loss','checkpoint']); w.writeheader(); w.writerow({'technique':'hemis_latent_aggregation','dataset':Path(a.train_pkl).stem.replace('_train',''),'epochs':a.epochs,'best_val_auc':max(r['val_auc'] for r in rows),'last_val_loss':rows[-1]['val_loss'],'checkpoint':str(bestp)})

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--train_pkl',required=True); p.add_argument('--val_pkl',required=True); p.add_argument('--img_dir',required=True); p.add_argument('--out_dir',required=True); p.add_argument('--summary_csv',required=True)
    p.add_argument('--epochs',type=int,default=10); p.add_argument('--batch',type=int,default=12); p.add_argument('--lr',type=float,default=3e-5); p.add_argument('--mask_p',type=float,default=0.3); p.add_argument('--num_workers',type=int,default=4); p.add_argument('--seed',type=int,default=42); p.add_argument('--amp',action='store_true')
    run(p.parse_args())
