from __future__ import annotations
import argparse,csv,os,pickle
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader,Dataset
from torchvision import transforms
from models.modeling_irene import IRENE, CONFIGS
DISEASES=['COPD','Bronchiectasis','Pneumothorax','Pneumonia','ILD','Tuberculosis','Lung cancer','Pleural effusion']
TK=40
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
    def forward(self,p): g=self.fc(p); return g[:,0].view(-1,1,1,1), g[:,1].view(-1,1,1), g[:,2].view(-1,1,1)
class Projector(nn.Module):
    def __init__(self): super().__init__(); self.txt=nn.Sequential(nn.Linear(768,768),nn.ReLU(),nn.Linear(768,768)); self.str=nn.Sequential(nn.Linear(94,128),nn.ReLU(),nn.Linear(128,94))
    def forward(self,cc,sex,age,lab):
        b=cc.size(0); ccp=self.txt(cc); s=torch.cat([age.view(b,1),sex.view(b,1),lab.squeeze(-1)],dim=1); sp=self.str(s)
        return ccp,sp[:,1:2].view(b,1,1),sp[:,0:1].view(b,1,1),sp[:,2:].view(b,lab.shape[1],1)

def mean_auc(y,p):
    y,p=y.cpu().numpy(),p.cpu().numpy(); z=[]
    for i in range(y.shape[1]):
        if len(np.unique(y[:,i]))>1: z.append(roc_auc_score(y[:,i],p[:,i]))
    return float(np.mean(z)) if z else float('nan')

def per_class(y,p):
    y,p=y.cpu().numpy(),p.cpu().numpy(); rows=[]
    for i in range(y.shape[1]):
        auc=float('nan') if len(np.unique(y[:,i]))<2 else float(roc_auc_score(y[:,i],p[:,i])); rows.append({'disease':DISEASES[i] if i<len(DISEASES) else f'Class_{i+1}','auc':auc})
    return rows

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--val_pkl',required=True); ap.add_argument('--img_dir',required=True); ap.add_argument('--ckpt',required=True); ap.add_argument('--mode',choices=['baseline','gating','gating_proj','gating_proj_distill'],required=True); ap.add_argument('--out_summary',required=True); ap.add_argument('--out_disease',required=True); ap.add_argument('--batch',type=int,default=16); ap.add_argument('--num_workers',type=int,default=2); a=ap.parse_args()
    tx=transforms.Compose([transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor()]); ds=DS(a.val_pkl,a.img_dir,tx); dl=DataLoader(ds,batch_size=a.batch,shuffle=False,num_workers=a.num_workers)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); m=IRENE(CONFIGS['IRENE'],224,zero_head=True,num_classes=8).to(dev)
    g=Gater().to(dev); p=Projector().to(dev)
    ck=torch.load(a.ckpt,map_location='cpu')
    if a.mode=='baseline': m.load_state_dict(ck.get('model') or ck.get('model_state_dict') or ck,strict=False)
    else:
        m.load_state_dict(ck['model'],strict=False); g.load_state_dict(ck['gater'],strict=False)
        if a.mode!='gating': p.load_state_dict(ck['proj'],strict=False)
    scenarios={'full':(1,1,1),'miss_img':(0,1,1),'miss_txt':(1,0,1),'miss_struct':(1,1,0)}
    scen_auc={}; full_y=None; full_p=None
    for s,(pi,pt,ps) in scenarios.items():
        ys=[];pr=[]
        for im,y,cc,demo,lab in dl:
            im,y,cc,demo,lab=im.to(dev),y.to(dev),cc.to(dev),demo.to(dev),lab.to(dev)
            sex=demo[:,1].view(-1,1,1); age=demo[:,0].view(-1,1,1); lab=lab.view(-1,lab.shape[-1],1)
            if a.mode=='baseline':
                im2=im*pi; cc2=cc*pt; lab2=lab*ps; sex2=sex*ps; age2=age*ps
            else:
                pres=torch.tensor([[pi,pt,ps]],dtype=torch.float32,device=dev).repeat(im.size(0),1); gi,gt,gs=g(pres)
                if a.mode=='gating':
                    im2,cc2,lab2,sex2,age2=im*gi,cc*gt,lab*gs,sex*gs,age*gs
                else:
                    ccp,sexp,agep,labp=p(cc,sex,age,lab)
                    im2=im*gi; cc2=cc*gt+ccp*(1-gt); sex2=sex*gs+sexp*(1-gs); age2=age*gs+agep*(1-gs); lab2=lab*gs+labp*(1-gs)
            logits,_,_=m(im2,cc2,lab2,sex2,age2); ys.append(y); pr.append(torch.sigmoid(logits))
        ycat=torch.cat(ys); pcat=torch.cat(pr); scen_auc[s]=mean_auc(ycat,pcat)
        if s=='full': full_y,full_p=ycat,pcat
    worst=min(v for v in scen_auc.values() if np.isfinite(v))
    Path(a.out_summary).parent.mkdir(parents=True,exist_ok=True)
    with open(a.out_summary,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['scenario','mean_auc']); w.writeheader(); [w.writerow({'scenario':k,'mean_auc':v}) for k,v in scen_auc.items()]; w.writerow({'scenario':'worst_case','mean_auc':worst})
    rows=per_class(full_y,full_p)
    with open(a.out_disease,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['disease','auc']); w.writeheader(); w.writerows(rows)

if __name__=='__main__': main()
