"""Event-aware fine-tuning, hard negatives and causal calibration.

Development train/val only. Existing weights and test cohorts untouched.
"""
import argparse
import copy
import json
import math
import time
from functools import partial
from itertools import product
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scripts.omnifall_data import RUN_ROOT, POSE_MODEL_SHA256, load_manifest
from scripts.omnifall_adapt import OUT, load_real, DualPoseConvGRU, atomic_json
from scripts.omnifall_train import load_split, contiguous_tracks, predict, alerts_for
from src.events.episode_decoder import episode_alerts, account


MODE="dual-one-euro"
WINDOW=96
CONTEXT=32


class EventAware(DualPoseConvGRU):
    """Pretrained causal skeleton encoder with a dedicated incident head."""
    def __init__(self):
        super().__init__(MODE)
        self.event_head=nn.Linear(64,1)

    def heads(self,x):
        raw=self.input(x[...,:91])
        smooth=self.smooth[0](x[...,91:159])
        z=raw+self.gate[0](torch.cat([raw,smooth,x[...,68:85]],-1))*smooth
        for conv,norm,d in zip(self.convs,self.norms,(1,2,4,8)):
            z=norm(z+self.dropout(F.gelu(conv(F.pad(z.transpose(1,2),(2*d,0))).transpose(1,2))))
        z=self.gru(z)[0]
        return self.head(z),self.event_head(z).squeeze(-1)

    def forward(self,x):
        phase,event=self.heads(x)
        # A normalized three-state output compatible with existing prediction
        # API: incident score, non-incident fallen, non-incident normal.
        p=event.sigmoid()
        fallen=(1-p)*phase.softmax(-1)[...,2]
        return torch.stack([1-p-fallen,p,fallen],-1).clamp(min=1e-7).log()


def event_targets(row,tail=.8):
    t=row["t"]
    y=row["y"]
    result=np.where(y>=0,0.,-1.).astype(np.float32)
    for onset,end in row["fall_events"]:
        positive=(t>=onset)&(t<=min(onset+3.8,end+tail))&(y>=0)
        result[positive]=1.
    return result


def pool(rows):
    xs,ys,es=[],[],[]
    for r in rows:
        e=event_targets(r)
        for a,b in contiguous_tracks(r):
            for start in range(a,b,WINDOW-CONTEXT):
                begin=max(a,start-CONTEXT)
                end=min(b,start+WINDOW-CONTEXT)
                y=r["y"][begin:end].copy()
                event=e[begin:end].copy()
                y[:start-begin]=-100
                event[:start-begin]=-1
                if not (y>=0).any():
                    continue
                xs.append(r["x"][begin:end])
                ys.append(y)
                es.append(event)
    x=np.zeros((len(xs),WINDOW,159),np.float32)
    y=np.full((len(xs),WINDOW),-100,np.int64)
    e=np.full((len(xs),WINDOW),-1,np.float32)
    for i,(a,b,c) in enumerate(zip(xs,ys,es)):
        x[i,:len(a)]=a
        y[i,:len(a)]=b
        e[i,:len(a)]=c
    return tuple(torch.from_numpy(a) for a in (x,y,e))


def augment(x):
    """Occasional whole-joint dropout in both streams, no label corruption."""
    x=x.clone()
    b,t,_=x.shape
    drop=(torch.rand(b,1,17,device=x.device)<.08)
    # Keep torso anchors intact; the current feature representation assumes
    # their existence. Only simulated limb occlusion, not invented poses.
    drop[..., [5,6,11,12]]=False
    for offset in (0,91):
        for part in (0,34):
            block=x[...,offset+part:offset+part+34].reshape(b,t,17,2)
            block.masked_fill_(drop[...,None],0)
    x[...,68:85].masked_fill_(drop,0)
    x[...,90]=(x[...,68:85]>0).float().mean(-1)
    return x


def batch_loss(model,pool,indices,device):
    x,y,e=(v[indices].to(device) for v in pool)
    x=augment(x)
    phase,event=model.heads(x)
    valid=e>=0
    target=e.clamp(min=0)
    prob=event.sigmoid()
    bce=F.binary_cross_entropy_with_logits(event,target,reduction="none")
    # Focal hard-example weighting, separate positive/negative normalization.
    focal=(target*(1-prob)+(1-target)*prob).detach().pow(1.5)
    pos=valid&(target>0)
    neg=valid&~pos
    event_loss=(bce*focal*pos).sum()/pos.sum().clamp(min=1)+(bce*focal*neg).sum()/neg.sum().clamp(min=1)
    # Hard negative window penalty targets high false incident scores.
    neg_max=prob.masked_fill(~neg,0).amax(1)
    hard=-torch.log1p(-neg_max.clamp(max=1-1e-6)).mean()
    # Multiple-instance positive supervision: at least one strong score in
    # every annotated event-containing training window.
    pos_max=prob.masked_fill(~pos,0).amax(1)
    mil=(-torch.log(pos_max.clamp(min=1e-6))*pos.any(1)).sum()/pos.any(1).sum().clamp(min=1)
    ce=F.cross_entropy(phase.transpose(1,2),y,ignore_index=-100)
    return event_loss+.25*ce+.2*hard+.35*mil


def balanced_indices(data,rng,n):
    positive=(data[2]>0).any(1).numpy()
    p=np.flatnonzero(positive)
    q=np.flatnonzero(~positive)
    if not len(p) or not len(q):
        raise ValueError("Both event and non-event training windows required")
    return np.concatenate([rng.choice(p,n//2,replace=len(p)<n//2),
                           rng.choice(q,n-n//2,replace=len(q)<n-n//2)])


def calibrate(real,rp,syn,sp,target_recall=.95):
    best=None
    for th,cf,rec in product((.35,.45,.55,.65,.75,.85,.9,.95), (0.,.1,.2), (.4,.8)):
        params=dict(threshold=th,confirm=cf,recovery=rec,support=0.,low=.65)
        fn=partial(episode_alerts,**params)
        rm,sm=account(real,rp,fn),account(syn,sp,fn)
        fp=max(rm["negative_fpr"],sm["negative_fpr"])
        fa=max(rm["false_alerts_per_hour"],sm["false_alerts_per_hour"])
        recall=min(rm["recall"],sm["recall"])
        rank=(fp<=.05,recall if fp<=.05 else recall-.7*fp,-fa)
        candidate=dict(params=params,real=rm,synthetic=sm,rank=list(rank),
                       target_recall=target_recall,
                       goal_met=bool(fp<=.05 and recall>=target_recall))
        if best is None or rank>tuple(best["rank"]):
            best=candidate
    return best


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=24)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--seed",type=int,default=4075)
    p.add_argument("--target-recall",type=float,default=.95)
    args=p.parse_args()
    if not 0 < args.target_recall <= 1:
        p.error("--target-recall must be in (0, 1]")
    if not POSE_MODEL_SHA256 or not torch.cuda.is_available():
        raise RuntimeError("Isolated CUDA run required")
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    rng=np.random.default_rng(args.seed)
    device=torch.device("cuda:0")
    manifest=json.loads((OUT/"manifest.json").read_text(encoding="utf-8"))
    real_train=load_real(manifest,"train",MODE)
    rpool=pool(real_train)
    del real_train
    ck=torch.load(OUT/"dual-one-euro-conv-gru-best.pt",map_location="cpu",weights_only=True)
    if ck["pose_model_sha256"]!=POSE_MODEL_SHA256 or ck["feature_mode"]!=MODE:
        raise ValueError("Pretrained checkpoint mismatch")
    model=EventAware().to(device)
    missing,unexpected=model.load_state_dict(ck["model_state_dict"],strict=False)
    if set(missing)!={"event_head.weight","event_head.bias"} or unexpected:
        raise ValueError("Unexpected checkpoint architecture mismatch")
    optim=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.005)
    if args.smoke:
        loss=batch_loss(model,rpool,balanced_indices(rpool,rng,16),device)
        loss.backward()
        optim.step()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite smoke loss")
        print("CUDA SMOKE",float(loss.detach()),flush=True)
        return
    entries=load_manifest()
    spool=pool(load_split(entries,"train",10.,MODE))
    real=load_real(manifest,"val",MODE)
    syn=load_split(entries,"val",10.,MODE)
    out=RUN_ROOT/"recall-v5"
    out.mkdir(exist_ok=True)
    print("DATA",len(rpool[0]),len(spool[0]),len(real),len(syn),flush=True)
    baseline=DualPoseConvGRU(MODE).to(device)
    baseline.load_state_dict(ck["model_state_dict"])
    rp0,sp0=predict(baseline,real,device),predict(baseline,syn,device)
    del baseline
    history=[]
    best=None
    for epoch in range(1,args.epochs+1):
        model.train()
        total=0.
        steps=max(1,math.ceil(len(spool[0])/128))
        started=time.monotonic()
        # Half event-containing windows and half negative windows in each
        # domain. Real share is deliberately bounded to avoid overfitting.
        for step in range(steps):
            optim.zero_grad(set_to_none=True)
            sl=batch_loss(model,spool,balanced_indices(spool,rng,128),device)
            rl=batch_loss(model,rpool,balanced_indices(rpool,rng,32),device)
            loss=.7*sl+.3*rl
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            optim.step()
            total+=float(loss.detach())
        print("EPOCH",epoch,"loss",round(total/steps,5),"seconds",round(time.monotonic()-started,1),flush=True)
        if epoch not in (1,2) and epoch%3 and epoch!=args.epochs:
            continue
        rp,sp=predict(model,real,device),predict(model,syn,device)
        for w in (1.,.75,.5):
            rpred=[w*a+(1-w)*b for a,b in zip(rp,rp0)]
            spred=[w*a+(1-w)*b for a,b in zip(sp,sp0)]
            c=calibrate(real,rpred,syn,spred,args.target_recall)
            c.update(epoch=epoch,event_model_weight=w)
            history.append(c)
            print("VAL",epoch,"weight",w,"real",round(c["real"]["recall"],4),"syn",round(c["synthetic"]["recall"],4),"fpr",round(max(c["real"]["negative_fpr"],c["synthetic"]["negative_fpr"]),4),"fa",round(max(c["real"]["false_alerts_per_hour"],c["synthetic"]["false_alerts_per_hour"]),2),flush=True)
            if best is None or tuple(c["rank"])>tuple(best["rank"]):
                best=c
                torch.save(dict(model_state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                                feature_mode=MODE,pose_model_sha256=POSE_MODEL_SHA256,
                                validation=best,architecture="EventAware",caucafall_used=False),out/"best.pt")
        atomic_json(out/"progress.json",dict(best=best,history=history,epoch=epoch,epochs=args.epochs,
                                             target_recall=args.target_recall,
                                             scope="development validation only",caucafall_used=False))
    atomic_json(out/"results.json",dict(best=best,history=history,caucafall_used=False,target_recall=args.target_recall,
                                        scope="development validation only"))
    print("FINAL",json.dumps(best),flush=True)


if __name__=="__main__":
    main()
