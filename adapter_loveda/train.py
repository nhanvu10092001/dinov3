import argparse,json,random,time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from safetensors.torch import load_file
from dinov3.models.vision_transformer import vit_base

class DatasetLoveDA(Dataset):
 def __init__(self,root,split,train=False):
  root=Path(root);self.train=train;self.items=[]
  for folder in root.rglob('images_png'):
   if split.lower() not in [p.lower() for p in folder.parts]:continue
   if not any(p.lower() in ('urban','rural') for p in folder.parts):continue
   masks=folder.parent/'masks_png'
   for p in sorted(folder.glob('*.png')):
    m=masks/p.name
    if m.exists():self.items.append((p,m))
  if not self.items:raise RuntimeError(f'No labelled images for {split} under {root}')
 def __len__(self):return len(self.items)
 def __getitem__(self,i):
  p,m=self.items[i];x=np.array(Image.open(p).convert('RGB').resize((1024,1024),Image.Resampling.BICUBIC));y=np.array(Image.open(m).resize((1024,1024),Image.Resampling.NEAREST),dtype=np.int64)
  if self.train and random.random()<.5:x=np.flip(x,1).copy();y=np.flip(y,1).copy()
  y=np.where((y>=1)&(y<=7),y-1,255);x=(x.astype(np.float32)/255-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
  return torch.from_numpy(x).permute(2,0,1),torch.from_numpy(y.copy())
class AdapterBlock(nn.Module):
 def __init__(self,c=128):
  super().__init__();self.local=nn.Sequential(nn.Conv2d(c,c,1),nn.GELU(),nn.Conv2d(c,c,3,padding=1,groups=c),nn.GELU(),nn.Conv2d(c,c,1));self.norm=nn.LayerNorm(c);self.att=nn.MultiheadAttention(c,4,batch_first=True);self.gate=nn.Conv2d(c*2,c,1);self.scale=nn.Parameter(torch.tensor(1e-2))
 def forward(self,x):
  b,s,c,h,w=x.shape;loc=self.local(x.reshape(b*s,c,h,w)).reshape(b,s,c,h,w);v=x.permute(0,3,4,1,2).reshape(b*h*w,s,c);v=self.norm(v);v=self.att(v,v,v,need_weights=False)[0].reshape(b,h,w,s,c).permute(0,3,4,1,2);g=torch.sigmoid(self.gate(torch.cat((loc,v),2).reshape(b*s,2*c,h,w))).reshape(b,s,c,h,w);return x+self.scale*(g*loc+(1-g)*v)
class Segmenter(nn.Module):
 def __init__(self,checkpoint,c=128,depth=6,taps=(4,8,12)):
  super().__init__();self.taps=taps;self.backbone=vit_base(patch_size=16,n_storage_tokens=4,qkv_bias=False,mask_k_bias=False,layerscale_init=1e-5,pos_embed_rope_base=100.,pos_embed_rope_normalize_coords='separate',pos_embed_rope_dtype='fp32',attn_type='dense',sparse_layers=[]);self.backbone.init_weights();sd={k.replace('reg_token','storage_tokens').replace('.gamma_1','.ls1.gamma').replace('.gamma_2','.ls2.gamma'):v for k,v in load_file(str(checkpoint)).items()};inc=self.backbone.load_state_dict(sd,strict=False);assert set(inc.missing_keys)=={'mask_token','rope_embed.periods'} and not inc.unexpected_keys;self.backbone.requires_grad_(False);self.backbone.eval();self.proj=nn.ModuleList([nn.Conv2d(768,c,1) for _ in taps]);self.blocks=nn.ModuleList([AdapterBlock(c) for _ in range(depth)]);self.decoder=nn.Sequential(nn.Conv2d(3*c,c,1),nn.GELU(),nn.Upsample(scale_factor=2,mode='bilinear',align_corners=False),nn.Conv2d(c,c,3,padding=1),nn.GELU(),nn.Upsample(scale_factor=2,mode='bilinear',align_corners=False),nn.Conv2d(c,c//2,3,padding=1),nn.GELU(),nn.Conv2d(c//2,7,1))
 def train(self,mode=True):super().train(mode);self.backbone.eval();return self
 def forward(self,x):
  with torch.no_grad():f=self.backbone.get_intermediate_layers(x,n=[i-1 for i in self.taps],reshape=True,norm=True)
  z=torch.stack([p(v) for p,v in zip(self.proj,f)],1)
  for block in self.blocks:z=block(z)
  logits=self.decoder(z.flatten(1,2));return F.interpolate(logits,size=x.shape[-2:],mode='bilinear',align_corners=False)
def evaluate(model,loader,device,limit):
 model.eval();conf=torch.zeros((7,7),dtype=torch.int64,device=device)
 with torch.inference_mode():
  for i,(x,y) in enumerate(loader):
   if limit and i>=limit:break
   x=x.to(device);y=y.to(device);pred=model(x).argmax(1);valid=y!=255;conf+=torch.bincount(7*y[valid]+pred[valid],minlength=49).reshape(7,7)
 diag=conf.diag();den=conf.sum(0)+conf.sum(1)-diag;iou=diag.float()/den.clamp_min(1);return {'miou':iou[den>0].mean().item(),'iou':iou.tolist(),'confusion':conf.cpu().tolist()}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data',required=True);ap.add_argument('--checkpoint',required=True);ap.add_argument('--output',default='/kaggle/working/adapter_run');ap.add_argument('--epochs',type=int,default=300);ap.add_argument('--patience',type=int,default=15);ap.add_argument('--min-delta',type=float,default=0.0001);ap.add_argument('--resume',default=None);ap.add_argument('--batch-size',type=int,default=1);ap.add_argument('--max-steps',type=int,default=0);ap.add_argument('--val-limit',type=int,default=0);ap.add_argument('--lr',type=float,default=0.0002);ap.add_argument('--channels',type=int,default=128);ap.add_argument('--depth',type=int,default=6);ap.add_argument('--seed',type=int,default=42);a=ap.parse_args();torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed);device='cuda' if torch.cuda.is_available() else 'cpu';out=Path(a.output);out.mkdir(parents=True,exist_ok=True);train=DatasetLoveDA(a.data,'Train',True);val=DatasetLoveDA(a.data,'Val');print('device',device,'train',len(train),'val',len(val),flush=True);tr=DataLoader(train,batch_size=a.batch_size,shuffle=True,num_workers=2,pin_memory=True);vl=DataLoader(val,batch_size=1,num_workers=2,pin_memory=True);model=Segmenter(a.checkpoint,a.channels,a.depth).to(device);opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=a.lr,weight_decay=.01);scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda');step=0;start=time.time();best=-1.0;bad=0;start_epoch=0;history=[]
 if a.resume:
  saved=torch.load(a.resume,map_location='cpu',weights_only=False);model.load_state_dict(saved['model'],strict=False);opt.load_state_dict(saved['optimizer']);scaler.load_state_dict(saved.get('scaler',{}));step=saved['step'];start_epoch=saved['epoch'];best=saved['best'];bad=saved['bad'];history=saved.get('history',[]);print('resume',start_epoch,step,flush=True)
 for epoch in range(start_epoch,a.epochs):
  model.train()
  for x,y in tr:
   x=x.to(device);y=y.to(device);opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'): logits=model(x);loss=F.cross_entropy(logits,y,ignore_index=255)
   if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
   scaler.scale(loss).backward();scaler.unscale_(opt);nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0);scaler.step(opt);scaler.update();step+=1
   if step%10==0:print('step',step,'loss',round(loss.item(),4),'elapsed',round(time.time()-start),flush=True)
   if a.max_steps and step>=a.max_steps:break
  metrics=evaluate(model,vl,device,a.val_limit);improved=metrics['miou']>best+a.min_delta;best=metrics['miou'] if improved else best;bad=0 if improved else bad+1;result={'settings':vars(a),'train_images':len(train),'validation_images_available':len(val),'validation_images_evaluated':min(len(val),a.val_limit) if a.val_limit else len(val),'step':step,'epoch':epoch+1,'metrics':metrics,'best_miou':best,'epochs_without_improvement':bad};history.append(result);(out/'metrics.json').write_text(json.dumps(history,indent=2));ck={'model':{k:v.cpu() for k,v in model.state_dict().items() if not k.startswith('backbone.')},'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'settings':vars(a),'metrics':metrics,'step':step,'epoch':epoch+1,'best':best,'bad':bad,'history':history};torch.save(ck,out/'last.pt');
  if improved:torch.save(ck,out/'best.pt')
  print('validation',json.dumps(result),flush=True)
  if a.patience and bad>=a.patience:print('early stopping',bad,flush=True);break
  if a.max_steps and step>=a.max_steps:break
if __name__=='__main__':main()
