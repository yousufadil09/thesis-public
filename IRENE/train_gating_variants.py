from __future__ import annotations
import argparse,csv,os,pickle,random
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader,Dataset
from torchvision import transforms
from models.modeling_irene import IRENE, CONFIGS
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
class Gater(nn.Module):
    def __init__(self): super().__init__(); self.fc=nn.Sequential(nn.Linear(3,16),nn.ReLU(),nn.Linear(16,3),nn.Sigmoid())
    def forward(self,p):
        g=self.fc(p); return g[:,0].view(-1,1,1,1), g[:,1].view(-1,1,1), g[:,2].view(-1,1,1)
class Projector(nn.Module):
    def __init__(self):
        super().__init__(); self.txt=nn.Sequential(nn.Linear(768,768),nn.ReLU(),nn.Linear(768,768)); self.str=nn.Sequential(nn.Linear(94,128),nn.ReLU(),nn.Linear(128,94))
    def forward(self,cc,sex,age,lab):
        b=cc.size(0); txt=self.txt(cc); s=torch.cat([age.view(b,1),sex.view(b,1),lab.squeeze(-1)],dim=1); sp=self.str(s)
        agep=sp[:,0:1].view(b,1,1); sexp=sp[:,1:2].view(b,1,1); labp=sp[:,2:].view(b,lab.shape[1],1)
        return txt,sexp,agep,labp

def auc(y,p):
    y,p=y.cpu().numpy(),p.cpu().numpy(); z=[]
    for i in range(y.shape[1]):
        if len(np.unique(y[:,i]))>1: z.append(roc_auc_score(y[:,i],p[:,i]))
    return float(np.mean(z)) if z else float('nan')

def run(a):
    seed(a.seed); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tx=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor()])
    tr,va=DS(a.train_pkl,a.img_dir,tx),DS(a.val_pkl,a.img_dir,tx)
    trl=DataLoader(tr,batch_size=a.batch,shuffle=True,num_workers=a.num_workers); vl=DataLoader(va,batch_size=a.batch,shuffle=False,num_workers=a.num_workers)
    m=IRENE(CONFIGS['IRENE'],224,zero_head=True,num_classes=8).to(dev); g=Gater().to(dev); p=Projector().to(dev)
    params=list(m.parameters())+list(g.parameters()) + (list(p.parameters()) if a.variant!='gating' else [])
    opt=torch.optim.AdamW(params,lr=a.lr); bce=nn.BCEWithLogitsLoss(); mse=nn.MSELoss(); kld=nn.KLDivLoss(reduction='batchmean'); rows=[]; best=-1
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    for e in range(1,a.epochs+1):
        m.train(); g.train(); p.train(); tl=[]
        for img,y,cc,demo,lab in trl:
            img,y,cc,demo,lab=img.to(dev),y.to(dev),cc.to(dev),demo.to(dev),lab.to(dev)
            sex=demo[:,1].view(-1,1,1); age=demo[:,0].view(-1,1,1); lab=lab.view(-1,lab.shape[-1],1)
            b=img.size(0)
            pres=torch.stack([(torch.rand(b,device=dev)>a.miss_p).float(),(torch.rand(b,device=dev)>a.miss_p).float(),(torch.rand(b,device=dev)>a.miss_p).float()],dim=1)
            gi,gt,gs=g(pres)
            cc_in,sex_in,age_in,lab_in=cc,sex,age,lab
            aux=0.0
            if a.variant in ['gating_proj','gating_proj_distill']:
                ccp,sexp,agep,labp=p(cc,sex,age,lab)
                cc_in=cc*gt + ccp*(1-gt); sex_in=sex*gs+sexp*(1-gs); age_in=age*gs+agep*(1-gs); lab_in=lab*gs+labp*(1-gs)
                aux = mse(ccp,cc.detach()) + mse(torch.cat([agep,sexp,labp],dim=1), torch.cat([age,sex,lab],dim=1).detach())
            logits,_,_=m(img*gi,cc_in,lab_in,sex_in,age_in)
            loss=bce(logits,y) + a.proj_w*aux
            if a.variant=='gating_proj_distill':
                with torch.no_grad(): full,_,_=m(img,cc,lab,sex,age)
                loss = loss + a.distill_w*kld(torch.log_softmax(logits,dim=1),torch.softmax(full,dim=1))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tl.append(loss.item())
        m.eval(); g.eval(); p.eval(); yl=[];pl=[];vloss=[]
        with torch.no_grad():
            for img,y,cc,demo,lab in vl:
                img,y,cc,demo,lab=img.to(dev),y.to(dev),cc.to(dev),demo.to(dev),lab.to(dev)
                sex=demo[:,1].view(-1,1,1); age=demo[:,0].view(-1,1,1); lab=lab.view(-1,lab.shape[-1],1)
                pres=torch.ones(img.size(0),3,device=dev); gi,gt,gs=g(pres)
                logits,_,_=m(img*gi,cc*gt,lab*gs,sex*gs,age*gs); vloss.append(bce(logits,y).item()); yl.append(y); pl.append(torch.sigmoid(logits))
        row={'epoch':e,'train_loss':float(np.mean(tl)),'val_loss':float(np.mean(vloss)),'val_auc':auc(torch.cat(yl),torch.cat(pl))}; rows.append(row); print(row)
        if np.isfinite(row['val_auc']) and row['val_auc']>best:
            best=row['val_auc']; torch.save({'model':m.state_dict(),'gater':g.state_dict(),'proj':p.state_dict(),'variant':a.variant,'val_auc':best,'epoch':e}, out/'best_model.pth')
    with open(out/'metrics.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(a.summary_csv,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['technique','dataset','best_val_auc','last_val_loss']); w.writeheader(); w.writerow({'technique':a.variant,'dataset':Path(a.train_pkl).stem.replace('_train',''),'best_val_auc':max(r['val_auc'] for r in rows),'last_val_loss':rows[-1]['val_loss']})

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--train_pkl',required=True); p.add_argument('--val_pkl',required=True); p.add_argument('--img_dir',required=True); p.add_argument('--out_dir',required=True); p.add_argument('--summary_csv',required=True)
    p.add_argument('--variant',choices=['gating','gating_proj','gating_proj_distill'],required=True)
    p.add_argument('--epochs',type=int,default=10); p.add_argument('--batch',type=int,default=12); p.add_argument('--lr',type=float,default=3e-5); p.add_argument('--miss_p',type=float,default=0.3); p.add_argument('--proj_w',type=float,default=0.1); p.add_argument('--distill_w',type=float,default=0.2); p.add_argument('--num_workers',type=int,default=4); p.add_argument('--seed',type=int,default=42)
    run(p.parse_args())
