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
class SetPerceiverFusion(nn.Module):
    def __init__(self,d=256,nc=8):
        super().__init__()
        self.img_enc=nn.Sequential(nn.Conv2d(3,32,3,2,1),nn.ReLU(),nn.Conv2d(32,64,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(64,d))
        self.txt_enc=nn.Linear(768,d)
        self.str_enc=nn.Linear(94,d)
        self.mod_embed=nn.Parameter(torch.randn(3,d)*0.02)
        self.attn=nn.MultiheadAttention(d,8,batch_first=True)
        self.latent=nn.Parameter(torch.randn(1,1,d)*0.02)
        self.head=nn.Linear(d,nc)
    def forward(self,img,cc,demo,lab,pres=None):
        b=img.size(0)
        m1=self.img_enc(img)
        m2=self.txt_enc(cc.mean(1))
        m3=self.str_enc(torch.cat([demo,lab],dim=1))
        toks=torch.stack([m1,m2,m3],dim=1)+self.mod_embed.unsqueeze(0)
        if pres is not None: toks=toks*pres.unsqueeze(-1)
        q=self.latent.expand(b,-1,-1)
        fused,_=self.attn(q,toks,toks)
        return self.head(fused.squeeze(1))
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
    m=SetPerceiverFusion(nc=8).to(dev); opt=torch.optim.AdamW(m.parameters(),lr=a.lr); bce=nn.BCEWithLogitsLoss(); rows=[]
    for e in range(1,a.epochs+1):
        m.train(); tl=[]
        for img,y,cc,demo,lab in trl:
            img,y,cc,demo,lab=img.to(dev),y.to(dev),cc.to(dev),demo.to(dev),lab.to(dev)
            pres=(torch.rand(img.size(0),3,device=dev)>a.miss_p).float()
            logits=m(img,cc,demo,lab,pres); loss=bce(logits,y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tl.append(loss.item())
        m.eval();yl=[];pl=[];vloss=[]
        with torch.no_grad():
            for img,y,cc,demo,lab in vl:
                img,y,cc,demo,lab=img.to(dev),y.to(dev),cc.to(dev),demo.to(dev),lab.to(dev)
                logits=m(img,cc,demo,lab,torch.ones(img.size(0),3,device=dev)); vloss.append(bce(logits,y).item()); yl.append(y); pl.append(torch.sigmoid(logits))
        rows.append({'epoch':e,'train_loss':float(np.mean(tl)),'val_loss':float(np.mean(vloss)),'val_auc':auc(torch.cat(yl),torch.cat(pl))}); print(rows[-1])
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    with open(out/'metrics.csv','w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(a.summary_csv,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['technique','best_val_auc','last_val_loss']); w.writeheader(); w.writerow({'technique':'set_perceiver_modality_agnostic_fusion','best_val_auc':max(r['val_auc'] for r in rows),'last_val_loss':rows[-1]['val_loss']})
if __name__=='__main__':
    p=argparse.ArgumentParser();
    p.add_argument('--train_pkl',required=True); p.add_argument('--val_pkl',required=True); p.add_argument('--img_dir',required=True)
    p.add_argument('--out_dir',required=True); p.add_argument('--summary_csv',required=True)
    p.add_argument('--epochs',type=int,default=1); p.add_argument('--batch',type=int,default=8); p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--max_train',type=int,default=64); p.add_argument('--max_val',type=int,default=64); p.add_argument('--miss_p',type=float,default=0.3); p.add_argument('--seed',type=int,default=42)
    run(p.parse_args())
