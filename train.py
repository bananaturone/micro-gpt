import argparse, json, math, time, hashlib
from pathlib import Path
import torch
from model import GPT
from modern import GPT as Modern
from baseline import GPT as Baseline

def main():
    p=argparse.ArgumentParser()
    for name,default in [('steps',300),('context',64),('batch',16),('width',64),('heads',4),('layers',2),('seed',42),('threads',2),('eval-every',50)]: p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--data',default='corpus.txt'); p.add_argument('--out',default='runs'); p.add_argument('--device',default='auto'); p.add_argument('--architecture',choices=['v1','v2','v3'],default='v3'); p.add_argument('--lr',type=float,default=.001); p.add_argument('--dropout',type=float,default=.1)
    a=p.parse_args()
    if min(a.steps,a.context,a.batch,a.width,a.heads,a.layers,a.threads,a.eval_every)<=0 or a.lr<=0: p.error('positive settings required')
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    raw=Path(a.data).read_bytes(); data=torch.tensor(list(raw),dtype=torch.long); cut=int(.9*len(data)); train,val=data[:cut],data[cut:]
    if min(len(train),len(val))<=a.context: p.error('corpus too short')
    rng=torch.Generator().manual_seed(a.seed+1)
    def batch(split,g):
        idx=torch.randint(len(split)-a.context,(a.batch,),generator=g)[:,None]+torch.arange(a.context)
        return split[idx].to(device),split[idx+1].to(device)
    config=dict(vocab=256,context=a.context,width=a.width,heads=a.heads,layers=a.layers)
    if a.architecture!='v1': config['dropout']=a.dropout
    model=({'v1':Baseline,'v2':GPT,'v3':Modern}[a.architecture])(**config).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr); history=[]; start=time.perf_counter(); best=float('inf'); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    for step in range(a.steps+1):
        if step%a.eval_every==0 or step==a.steps:
            model.eval(); g=torch.Generator().manual_seed(a.seed+2)
            with torch.no_grad(): losses={name:sum(model(*batch(split,g))[1].item() for _ in range(12))/12 for name,split in [('train',train),('validation',val)]}
            history.append(dict(step=step,**losses,validation_perplexity=math.exp(losses['validation']))); print(history[-1],flush=True)
            if losses['validation']<best:
                best=losses['validation']; torch.save(dict(config=config,architecture=a.architecture,state=model.state_dict(),step=step),out/'best.pt')
            model.train()
        if step==a.steps: break
        warm=min(20,max(1,a.steps//10)); scale=(step+1)/warm if step<warm else .1+.9*(1+math.cos(math.pi*(step-warm)/max(1,a.steps-warm)))/2
        for group in opt.param_groups: group['lr']=a.lr*scale
        opt.zero_grad(set_to_none=True); loss=model(*batch(train,rng))[1]; loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
    torch.save(dict(config=config,architecture=a.architecture,state=model.state_dict(),step=a.steps),out/'last.pt')
    metrics=dict(settings=vars(a),device=device,torch_version=str(torch.__version__),corpus_sha256=hashlib.sha256(raw).hexdigest(),parameters=sum(p.numel() for p in model.parameters()),seconds=time.perf_counter()-start,history=history)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
if __name__=='__main__': main()
