"""Distil 104 Step 70 on fresh 103 episodes, withholding whole lanes."""
from pathlib import Path
import torch
from policy_100 import Policy
from export_104 import CK,SHA
import hashlib
from long_104 import sequences
from scene_103 import external
from env_103 import State
OUT=Path(__file__).parent/'runs/104_deploy'
def teacher():
    assert hashlib.sha256(CK.read_bytes()).hexdigest()==SHA
    t=Policy().eval()
    t.load_state_dict(torch.load(CK,map_location='cpu',weights_only=True)['model'])
    return t.requires_grad_(False)

@torch.no_grad()
def collect():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    net=teacher()
    b=108
    e,cmd,push=sequences(104707, b,560,.7)
    initial=e.s
    rows=[]; valid=[]
    for i,c in enumerate(cmd):
        x=e.observe(c)
        valid.append(~e.fall)
        rows.append(x.clone())
        action=net(x)
        jitter=torch.randn_like(action)*.016
        jitter[::3]=0
        jitter[:,4:]=0
        action=(action+jitter).clamp(-1,1)
        if i%4: action[:,2:]=e.old[:,2:]
        e.advance(action,external(e.s,push[i]))
        if e.fall.any():
            e.s=State(*(torch.where(e.fall.view(-1,*([1]*(a.ndim-1))),v,a) for a,v in zip(e.s,initial)))
            e.mem=e.mem.reset(e.fall)
        if i%80==79:print(i,int(e.fall.sum()),flush=True)
    data=torch.stack(rows,1)
    mask=torch.stack(valid,1)
    assert torch.isfinite(data[mask]).all()
    torch.save((data,mask),OUT/'observations.pt')

def fit(width=8, *, out=OUT,source=teacher,step=70,sha=SHA,version='104_s0_069_transfer'):
    import json
    torch.set_num_threads(1)
    torch.manual_seed(104708)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    t=source().to(device)
    mj=torch.load(out/'mj.pt',map_location='cpu',weights_only=True)
    train,valid=mj[:-4],mj[-4:]
    if (out/'observations.pt').exists():
        raw=torch.load(out/'observations.pt',map_location='cpu',weights_only=True)
        data,mask=raw if isinstance(raw,tuple) else (raw,torch.ones(raw.shape[:2],dtype=torch.bool))
        train.append(data[:-12][mask[:-12]])
        valid.append(data[-12:][mask[-12:]])
    x=torch.cat(train).to(device)
    val=torch.cat(valid).to(device)
    # Perturb coherent histories, also cover longer accumulated heading and lateral errors.
    scale=x.new_tensor([.14,.18,.11,.14,.14,.11,.11,.11,.13,.18,.09,.08,.11,.1,
                        .1,.1,.11,.09,0,0,0,0,.5,.4,0,.09,.08,0])
    extras=[]
    for k in range(3):
        a=x+scale*(torch.randn_like(x)*.28+torch.randn_like(x[:,:1]))*(.4+k*.55)
        a[:,:,10]=torch.where(x[:,:,24]>0,0.,a[:,:,10])
        a[:,:,9]=torch.where(x[:,:,24]>0,a[:,:,9],0.)
        extras.append(a.clamp(-5,5))
    x=torch.cat([x,*extras])
    y=torch.cat([t(batch) for batch in x.split(4096)])
    truth=t(val)
    student=Policy(width=width).to(device)
    with torch.no_grad():
        student.actor[4].weight[4:].zero_()
        student.actor[4].bias[4:].zero_()
    opt=torch.optim.AdamW(student.parameters(),lr=.003,weight_decay=.00001)
    steps=9000
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.00005)
    scale=x.new_tensor([2.,1.6,1.,1.,1.,1.])
    best=float('inf')
    for i in range(1,steps+1):
        idx=torch.randint(len(x),(1024,),device=device)
        pred=student(x[idx])
        loss=((pred-y[idx])*scale).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        lr.step()
        if i%500==0:
            with torch.no_grad():
                err=student(val)-truth
                score=float((err*scale).square().mean())
                stats=dict(step=i,width=width,train=len(x)//4,val=len(val),
                           rms=err.square().mean(0).sqrt().tolist(),score=score)
                print(stats,flush=True)
                if score<best:
                    best=score
                    torch.save(dict(step=step,teacher_sha256=sha,config=dict(version=version),distill=stats,
                                    model=student.state_dict()),out/'student.pt')
                    (out/'fit.json').write_text(json.dumps(stats,indent=2))

if __name__=='__main__':
    import sys
    if '--reuse' not in sys.argv: collect()
    fit()
