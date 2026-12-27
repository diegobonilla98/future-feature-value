"""One fixed slot. Trusted CUDA evaluator. A candidate is a literal policy specification."""
import argparse, ast, json, math, os, time
from pathlib import Path
import torch
from torch.nn import functional as F
D, K = 16, 4
SHOTS = [4,8,16,32,64]
REFERENCE = dict(width=16, steps=100, lr=.02, mask=[1]*8, target=0., blend=[0.,0.,0.], mode="learned")


def config(path):
    if path.is_symlink() or path.stat().st_size>8192: raise ValueError('oversized file or link')
    tree=ast.parse(path.read_text())
    if len(tree.body)!=1 or not isinstance(tree.body[0],ast.Assign): raise ValueError('one POLICY literal required')
    node=tree.body[0]
    if len(node.targets)!=1 or getattr(node.targets[0],'id',None)!='POLICY': raise ValueError('expected POLICY')
    c=ast.literal_eval(node.value)
    if type(c)!=dict or set(c)!=set(REFERENCE): raise ValueError('incorrect keys')
    if c['mode'] not in ('current','learned'): raise ValueError('unknown mode')
    if type(c['width'])!=int or c['width'] not in (4,8,16,32): raise ValueError('width')
    if type(c['steps'])!=int or c['steps']!=100: raise ValueError('step budget')
    for key,n in [('mask',8),('blend',3)]:
        if type(c[key])!=list or len(c[key])!=n: raise ValueError(key)
    for x in c['mask']+c['blend']+[c['lr'],c['target']]:
        if type(x) not in (int,float) or not math.isfinite(x) or not 0<=x<=1: raise ValueError('invalid number')
    if not .003<=c['lr']<=.05 or sum(c['blend'])>.9 or not any(c['mask']): raise ValueError('bounds')
    if not all(x in [0,1] for x in c['mask']): raise ValueError('mask')
    return c


def gather(a, idx):
    return a.gather(1,idx[:,None]).squeeze(1)


def world(b,seed,draws):
    torch.manual_seed(seed)
    # Seven independent hidden products in a shared random orthonormal frame.
    u=torch.linalg.qr(torch.randn(b,D,14,device='cuda')).Q.reshape(b,D,7,2)
    def sample(n):
        x=torch.randn(b,n,D,device='cuda')
        y=(x@u.flatten(2)).reshape(b,n,7,2).prod(-1)
        return x,y
    freq=(torch.randn(b,K,device='cuda')*1.35).softmax(-1)
    # Independent training sets for each binary detector. Last detector is a later common update.
    x,y=sample(512)
    noise=torch.rand(b,1,7,device='cuda')*.32
    noise[:,:,:2]=.02
    noise[:,:,6]=.02
    labels=y.sign()*torch.where(torch.rand_like(y)<noise,-1.,1.)
    moment=torch.einsum('bni,bnk,bnj->bkij',x,labels,x)/512
    lam,vec=torch.linalg.eigh(moment)
    top,bot=vec[...,-1],vec[...,0]
    w=torch.stack((top+bot,top-bot),-1).transpose(1,2).contiguous()/math.sqrt(2)
    initial=w.clone()
    w.requires_grad_()
    def features(x):
        return (x@F.normalize(w,dim=1).flatten(2)).reshape(b,-1,7,2).prod(-1)
    opt=torch.optim.Adam([w],lr=.012)
    for i in range(12):
        loss=F.softplus(-2*labels*features(x)).mean(1).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    if not torch.isfinite(w.grad).all() or not torch.isfinite(w).all(): raise RuntimeError('invalid gradient')
    update=(w.detach()-initial).square().mean().sqrt().item()
    if update<=0: raise RuntimeError('missing update')
    w=w.detach()
    # Quality on new labels. No examples from future probes.
    xv,yv=sample(192)
    val=yv.sign()*torch.where(torch.rand_like(yv)<noise,-1.,1.)
    z=features(xv)
    val_loss=F.softplus(-2*val*z)
    gain=(math.log(2)-val_loss.mean(1))[:,2:6]
    acc=(val*z>0).float().mean(1)[:,2:6]
    # Historical prefix: binary tasks from a mixture of one proposal factor and one incumbent.
    # Only the labels and observations are used to construct the policy input.
    count,n=16,48
    ids=torch.multinomial(freq,count,replacement=True)
    xp,yp=sample(count*n)
    yp=yp.view(b,count,n,7)
    old=torch.randint(2,(b,count),device='cuda')
    yp=(yp.gather(3,(2+ids)[:,:,None,None].expand(-1,-1,n,1))+
        .8*yp.gather(3,old[:,:,None,None].expand(-1,-1,n,1))).sign()
    activation=features(xp).view(b,count,n,7)[:,:,:,2:6]
    proxy=(yp*activation.sign()).mean(2)
    reuse=proxy.square().mean(1)
    evidence=torch.stack([gain,acc,reuse,proxy.mean(1),proxy.amax(1),
        (proxy>.25).float().mean(1),lam[:,2:6,-1]-lam[:,2:6,0],val_loss.std(1)[:,2:6]],-1)
    # Intervene on the third slot, keeping the first two and the fourth identical.
    # The 4th detector was batched for efficiency. Neither it nor its outputs enter the policy.
    def probes(n):
        x,y=sample(n)
        z=features(x)
        design=torch.stack([z[:,:,0:1].expand(-1,-1,K),z[:,:,1:2].expand(-1,-1,K),
                            z[:,:,2:6],z[:,:,6:7].expand(-1,-1,K)],-1).transpose(1,2)
        return design,(y[:,:,2:6]+.65*y[:,:,6:7]-.45*y[:,:,0:1]).sign()
    xs,ys=probes(draws*64)
    xq,yq=probes(512)
    xs=xs.reshape(b,K,draws,64,4)
    ys=ys.view(b,1,draws,64,K)
    scores=[]
    for shot in SHOTS:
        a=xs[:,:,:,:shot]
        weights=torch.linalg.solve(a.mT@a+torch.eye(4,device='cuda'),a.mT@ys[:,:,:,:shot])
        pred=xq[:,:,None]@weights
        scores.append((pred*yq[:,None,None]>0).float().mean((2,3)))
    curve=torch.stack(scores,-1)
    cost=torch.where(curve>=.75,torch.tensor(SHOTS,device='cuda'),65).amin(-1).float()
    # Previous-task retention using a fresh query set for prefix labels.
    xt,yt=sample(count*64)
    yt=yt.view(b,count,64,7)
    true=(yt.gather(3,(2+ids)[:,:,None,None].expand(-1,-1,64,1))+
          .8*yt.gather(3,old[:,:,None,None].expand(-1,-1,64,1))).sign()
    def bank(x,n):
        z=features(x).view(b,count,n,7)
        return torch.stack([z[...,0:1].expand(-1,-1,-1,K),z[...,1:2].expand(-1,-1,-1,K),z[...,2:6]],-1).transpose(2,3)
    train=bank(xp,n)
    readout=torch.linalg.solve(train.mT@train+torch.eye(3,device='cuda'),train.mT@yp[:,:,None])
    retention=((bank(xt,64)@readout)*true[:,:,None]>0).float().mean((1,3,4))
    return dict(x=evidence,cost=cost,curve=curve,prior=freq,retention=retention,update=update)


def expected(m,prior):
    return (m*prior[:,None,:]).sum(-1)


def standard(x):
    return (x-x.mean(1,keepdim=True))/x.std(1,keepdim=True).clamp_min(.0001)


def learn(train,test,c,seed):
    torch.manual_seed(seed)
    # Observe proxy-future outcomes only in training worlds. Score all actions with the same network.
    reward=1-expected(train['cost'],train['prior'])/65
    area=expected(train['curve'].mean(-1),train['prior'])
    t=c['target']
    target=(1-t)*reward+t*area
    x=train['x']
    mu,sd=x.mean((0,1)),x.std((0,1)).clamp_min(1e-5)
    def prep(z):
        return (z-mu)/sd*torch.tensor(c['mask'],device='cuda')
    net=torch.nn.Sequential(torch.nn.Linear(8,c['width']),torch.nn.SiLU(),torch.nn.Linear(c['width'],1)).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=c['lr'])
    before=net[0].weight.detach().clone()
    for _ in range(c['steps']):
        score=net(prep(x)).squeeze(-1)
        loss=F.mse_loss(score,target)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if not all(torch.isfinite(p.grad).all() for p in net.parameters()) or torch.equal(before,net[0].weight): raise RuntimeError('policy update')
    return net(prep(test)).squeeze(-1).detach(),loss.item()


def study(seed,c,profile):
    b=16 if profile=='smoke' else 64
    tr=world(64 if profile=='smoke' else 256,seed,4)
    ev=world(b,seed+1,8)
    x=ev['x']
    pred,loss=learn(tr,x,c,seed+2)
    heur=standard(x[:,:,[0,2,3]])
    chosen=standard(pred)*(1-sum(c['blend']))+(heur*torch.tensor(c['blend'],device='cuda')).sum(-1)
    if c['mode']=='current': chosen=x[:,:,0]
    arms=dict(policy=chosen,current=x[:,:,0],frequency=x[:,:,2],hybrid=heur[:,:,0]+heur[:,:,1],
              signed=x[:,:,3],random=torch.zeros_like(pred))
    arms['random'][:,0]=1 # exchangeable candidate ordering
    selectors={key:s.argmax(1) for key,s in arms.items()}
    f=ev['prior']
    priors=dict(stable=f,uniform=torch.ones_like(f)/K)
    priors['reversed']=(-f.log()).softmax(-1)
    metrics={'train_loss':loss,'feature_update':ev['update']}
    records={}
    for regime,prior in priors.items():
        C=expected(ev['cost'],prior)
        vals={'cost':C,'miss':expected((ev['cost']==65).float(),prior),
              'accuracy':expected(ev['curve'].mean(-1),prior),'retention':ev['retention']}
        sets={**selectors,'oracle':C.argmin(1)}
        for name,ids in sets.items():
            for k,v in vals.items():
                key=f'{regime}_{name}_{k}'
                a=gather(v,ids)
                records[key]=a
                metrics[key]=a.mean().item()
    metrics['combined_score']=65-metrics['stable_policy_cost']
    return metrics,torch.stack(list(records.values()),1).cpu().tolist(),list(records)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--program_path',type=Path,required=True)
    ap.add_argument('--results_dir',type=Path,required=True)
    ap.add_argument('--profile',default='search',choices=['smoke','search','diagnostic'])
    ap.add_argument('--num_replications',type=int,default=int(os.getenv('NUM_REPLICATIONS','1')))
    ap.add_argument('--diagnostic_seed',type=int)
    args=ap.parse_args()
    out=args.results_dir
    out.mkdir(exist_ok=True,parents=True)
    try: c=config(args.program_path)
    except Exception as e:
        (out/'metrics.json').write_text('{"combined_score":-1}')
        (out/'correct.json').write_text(json.dumps({'correct':False,'error':str(e)[:150]}))
        return
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.monotonic()
    runs=[]
    base={'smoke':12000,'search':22000,'diagnostic':args.diagnostic_seed}[args.profile]
    for i in range(args.num_replications):
        s=base+10*i
        row,records,keys=study(s,c,args.profile)
        runs.append(row)
        (out/f'worlds_{i}.json').write_text(json.dumps(dict(seed=s,columns=keys,rows=records),allow_nan=False))
    result={k:sum(r[k] for r in runs)/len(runs) for k in runs[0]}
    result.update(seconds=time.monotonic()-start,peak_mb=torch.cuda.max_memory_allocated()/2**20)
    assert all(map(math.isfinite,result.values()))
    (out/'metrics.json').write_text(json.dumps(result,allow_nan=False))
    (out/'correct.json').write_text('{"correct":true}')
    print('CUDA',torch.cuda.get_device_name(),json.dumps({k:result[k] for k in ['combined_score','train_loss','peak_mb','seconds','feature_update','stable_policy_cost','stable_current_cost','stable_frequency_cost','stable_hybrid_cost']}))


if __name__=='__main__': main()
