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

TK_LIM=40

def seed_all(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

class DS(Dataset):
    def __init__(self,pkl,img_dir,tx):
        self.data=pickle.load(open(pkl,'rb')); self.keys=list(self.data.keys()); self.img_dir=img_dir; self.tx=tx
    def __len__(self): return len(self.keys)
    def __getitem__(self,i):
        k=self.keys[i]; r=self.data[k]
        img=self.tx(Image.open(os.path.join(self.img_dir,f"{k}.png")).convert('RGB'))
        cc=np.asarray(r['pdesc'],np.float32); cc=cc[0] if cc.ndim==3 else cc
        if cc.shape[0]<TK_LIM: cc=np.concatenate([cc,np.zeros((TK_LIM-cc.shape[0],cc.shape[1]),np.float32)],0)
        cc=cc[:TK_LIM]
        return img,torch.tensor(np.asarray(r['label'],np.float32)),torch.tensor(cc),torch.tensor(np.asarray(r['bics'],np.float32)),torch.tensor(np.asarray(r['bts'],np.float32))

def auc(y,p):
    y,p=y.cpu().numpy(),p.cpu().numpy(); a=[]
    for i in range(y.shape[1]):
        if len(np.unique(y[:,i]))>1: a.append(roc_auc_score(y[:,i],p[:,i]))
    return float(np.mean(a)) if a else float('nan')

class MissingTokenAdapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.img_token=nn.Parameter(torch.zeros(1,3,224,224))
        self.txt_token=nn.Parameter(torch.zeros(1,1,768))
        self.txt_mask_proj=nn.Linear(1,768)
    def forward(self,img,cc,pres_img,pres_txt):
        # presence masks are 1 if available, 0 if missing
        img = pres_img*img + (1-pres_img)*self.img_token
        txt_mask = self.txt_mask_proj((1-pres_txt).float())
        cc = pres_txt*cc + (1-pres_txt)*self.txt_token + txt_mask
        return img, cc

def run(a):
    seed_all(a.seed); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tx=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor()])
    tr,va=DS(a.train_pkl,a.img_dir,tx),DS(a.val_pkl,a.img_dir,tx)
    tr.keys=tr.keys[:a.max_train]; va.keys=va.keys[:a.max_val]
    trl=DataLoader(tr,batch_size=a.batch,shuffle=True,num_workers=2); vl=DataLoader(va,batch_size=a.batch,shuffle=False,num_workers=2)
    model=IRENE(CONFIGS['IRENE'],224,zero_head=True,num_classes=8).to(dev)
    adapter=MissingTokenAdapter().to(dev)
    opt=torch.optim.AdamW(list(model.parameters())+list(adapter.parameters()),lr=a.lr)
    bce=nn.BCEWithLogitsLoss(); rows=[]
    for ep in range(1,a.epochs+1):
        model.train(); adapter.train(); tl=[]
        for img,y,cc,demo,lab in trl:
            img,y,cc,demo,lab=img.to(dev),y.to(dev),cc.to(dev),demo.to(dev),lab.to(dev)
            sex=demo[:,1].view(-1,1,1); age=demo[:,0].view(-1,1,1); lab=lab.view(-1,lab.shape[-1],1)
            b=img.size(0)
            pres_img=(torch.rand(b,1,1,1,device=dev)>a.miss_p).float()
            pres_txt=(torch.rand(b,1,1,device=dev)>a.miss_p).float()
            img,cc=adapter(img,cc,pres_img,pres_txt)
            logits,_,_=model(img,cc,lab,sex,age); loss=bce(logits,y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tl.append(loss.item())
        model.eval(); yl=[];pl=[]; vloss=[]
        with torch.no_grad():
            for img,y,cc,demo,lab in vl:
                img,y,cc,demo,lab=img.to(dev),y.to(dev),cc.to(dev),demo.to(dev),lab.to(dev)
                sex=demo[:,1].view(-1,1,1); age=demo[:,0].view(-1,1,1); lab=lab.view(-1,lab.shape[-1],1)
                b=img.size(0)
                pres_img=(torch.rand(b,1,1,1,device=dev)>a.val_miss_p).float()
                pres_txt=(torch.rand(b,1,1,device=dev)>a.val_miss_p).float()
                img,cc=adapter(img,cc,pres_img,pres_txt)
                logits,_,_=model(img,cc,lab,sex,age)
                vloss.append(bce(logits,y).item()); yl.append(y); pl.append(torch.sigmoid(logits))
        r={'epoch':ep,'train_loss':float(np.mean(tl)),'val_loss':float(np.mean(vloss)),'val_auc':auc(torch.cat(yl),torch.cat(pl))}
        print(r); rows.append(r)
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    with open(out/'metrics.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(a.summary_csv,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['technique','best_val_auc','last_val_loss','miss_p']); w.writeheader(); w.writerow({'technique':'missing_tokens_presence_masks','best_val_auc':max(x['val_auc'] for x in rows),'last_val_loss':rows[-1]['val_loss'],'miss_p':a.miss_p})

if __name__=='__main__':
    p=argparse.ArgumentParser();
    p.add_argument('--train_pkl',required=True); p.add_argument('--val_pkl',required=True); p.add_argument('--img_dir',required=True)
    p.add_argument('--out_dir',required=True); p.add_argument('--summary_csv',required=True)
    p.add_argument('--epochs',type=int,default=1); p.add_argument('--batch',type=int,default=8); p.add_argument('--lr',type=float,default=3e-5)
    p.add_argument('--max_train',type=int,default=64); p.add_argument('--max_val',type=int,default=64)
    p.add_argument('--miss_p',type=float,default=0.3); p.add_argument('--val_miss_p',type=float,default=0.3); p.add_argument('--seed',type=int,default=42)
    run(p.parse_args())
