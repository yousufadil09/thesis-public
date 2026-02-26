from __future__ import annotations
import argparse,csv,os,pickle,random
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader,Dataset
from torchvision import transforms
TK=40

def seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
class DS(Dataset):
    def __init__(self,pkl,img,tx): self.d=pickle.load(open(pkl,'rb')); self.k=list(self.d.keys()); self.img=img; self.tx=tx
    def __len__(self): return len(self.k)
    def __getitem__(self,i):
        k=self.k[i]; r=self.d[k]; im=self.tx(Image.open(os.path.join(self.img,f"{k}.png")).convert('RGB'))
        cc=np.asarray(r['pdesc'],np.float32); cc=cc[0] if cc.ndim==3 else cc
        if cc.shape[0]<TK: cc=np.concatenate([cc,np.zeros((TK-cc.shape[0],cc.shape[1]),np.float32)],0)
        return im,torch.tensor(np.asarray(r['label'],np.float32)),torch.tensor(cc[:TK]),torch.tensor(np.asarray(r['bics'],np.float32)),torch.tensor(np.asarray(r['bts'],np.float32))
class UncertaintyFusion(nn.Module):
    def __init__(self,nc=8,d=128):
        super().__init__()
        self.img=nn.Sequential(nn.Conv2d(3,16,3,2,1),nn.ReLU(),nn.Dropout(0.2),nn.Conv2d(16,32,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(32,d))
        self.txt=nn.Sequential(nn.Linear(768,d),nn.ReLU(),nn.Dropout(0.2))
        self.str=nn.Sequential(nn.Linear(94,d),nn.ReLU(),nn.Dropout(0.2))
        self.heads=nn.ModuleList([nn.Linear(d,nc) for _ in range(3)])
        self.logvars=nn.ModuleList([nn.Linear(d,nc) for _ in range(3)])
    def forward(self,img,cc,demo,lab,pres=None):
        fi=self.img(img); ft=self.txt(cc.mean(1)); fs=self.str(torch.cat([demo,lab],1))
        feats=[fi,ft,fs]; logits=[]; vars=[]
        for i,f in enumerate(feats):
            logits.append(self.heads[i](f)); vars.append(torch.exp(self.logvars[i](f)).clamp(min=1e-4,max=10.0))
        if pres is None: pres=[1.0,1.0,1.0]
        weights=[]
        for i in range(3):
            p = pres[:,i].unsqueeze(1) if torch.is_tensor(pres) else pres[i]
            weights.append(p/vars[i])
        wsum=weights[0]+weights[1]+weights[2]+1e-8
        fused=(weights[0]*logits[0]+weights[1]*logits[1]+weights[2]*logits[2])/wsum
        return fused, logits, vars
def auc(y,p):
    y,p=y.cpu().numpy(),p.cpu().numpy(); z=[]
    for i in range(y.shape[1]):
        if len(np.unique(y[:,i]))>1: z.append(roc_auc_score(y[:,i],p[:,i]))
    return float(np.mean(z)) if z else float('nan')
def run(a):
    seed(a.seed); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tx=transforms.Compose([transforms.Resize((128,128)),transforms.ToTensor()])
    tr,va=DS(a.train_pkl,a.img_dir,tx),DS(a.val_pkl,a.img_dir,tx); tr.k=tr.k[:a.max_train]; va.k=va.k[:a.max_val]
    trl=DataLoader(tr,batch_size=a.batch,shuffle=True,num_workers=2); vl=DataLoader(va,batch_size=a.batch,shuffle=False,num_workers=2)
    m=UncertaintyFusion().to(dev); opt=torch.optim.AdamW(m.parameters(),lr=a.lr); bce=nn.BCEWithLogitsLoss(); rows=[]
    for e in range(1,a.epochs+1):
        m.train(); tl=[]
        for img,y,cc,demo,lab in trl:
            img,y,cc,demo,lab=img.to(dev),y.to(dev),cc.to(dev),demo.to(dev),lab.to(dev)
            pres=(torch.rand(img.size(0),3,device=dev)>a.miss_p).float()
            fused,mods,vars_=m(img,cc,demo,lab,pres)
            loss=bce(fused,y)
            for lg,v in zip(mods,vars_):
                loss = loss + 0.05*((torch.sigmoid(lg)-y).pow(2)/(v+1e-8)+torch.log(v)).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tl.append(loss.item())
        m.eval(); yl=[];pl=[];vloss=[]
        with torch.no_grad():
            for img,y,cc,demo,lab in vl:
                img,y,cc,demo,lab=img.to(dev),y.to(dev),cc.to(dev),demo.to(dev),lab.to(dev)
                fused,_,_=m(img,cc,demo,lab,torch.ones(img.size(0),3,device=dev))
                vloss.append(bce(fused,y).item()); yl.append(y); pl.append(torch.sigmoid(fused))
        rows.append({'epoch':e,'train_loss':float(np.mean(tl)),'val_loss':float(np.mean(vloss)),'val_auc':auc(torch.cat(yl),torch.cat(pl))}); print(rows[-1])
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    with open(out/'metrics.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(a.summary_csv,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['technique','best_val_auc','last_val_loss']); w.writeheader(); w.writerow({'technique':'uncertainty_aware_fusion','best_val_auc':max(r['val_auc'] for r in rows),'last_val_loss':rows[-1]['val_loss']})
if __name__=='__main__':
    p=argparse.ArgumentParser();
    p.add_argument('--train_pkl',required=True); p.add_argument('--val_pkl',required=True); p.add_argument('--img_dir',required=True)
    p.add_argument('--out_dir',required=True); p.add_argument('--summary_csv',required=True)
    p.add_argument('--epochs',type=int,default=1); p.add_argument('--batch',type=int,default=8); p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--max_train',type=int,default=64); p.add_argument('--max_val',type=int,default=64); p.add_argument('--miss_p',type=float,default=0.3); p.add_argument('--seed',type=int,default=42)
    run(p.parse_args())
