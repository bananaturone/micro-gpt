import argparse, json, math, time
from pathlib import Path
import torch
from model import GPT

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='corpus.txt'); p.add_argument('--steps',type=int,default=300)
    p.add_argument('--context',type=int,default=32); p.add_argument('--batch',type=int,default=16)
    p.add_argument('--seed',type=int,default=42); p.add_argument('--out',default='runs')
    p.add_argument('--device',default='auto'); p.add_argument('--threads',type=int,default=2)
    a=p.parse_args(); torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    text=Path(a.data).read_text(encoding='utf-8'); chars=sorted(set(text)); ids={c:i for i,c in enumerate(chars)}
    data=torch.tensor([ids[c] for c in text]); cut=int(.9*len(data)); train,val=data[:cut],data[cut:]
    if min(len(train),len(val))<=a.context: p.error('corpus too short for context')
    def batch(split):
        starts=torch.randint(len(split)-a.context,(a.batch,)); x=torch.stack([split[i:i+a.context] for i in starts]); y=torch.stack([split[i+1:i+a.context+1] for i in starts]); return x.to(device),y.to(device)
    config=dict(vocab=len(chars),context=a.context); model=GPT(**config).to(device); opt=torch.optim.AdamW(model.parameters(),lr=.003)
    history=[]; start=time.time()
    for step in range(a.steps+1):
        if step%50==0 or step==a.steps:
            model.eval()
            with torch.no_grad():
                losses={name:sum(model(*batch(split))[1].item() for _ in range(10))/10 for name,split in [('train',train),('validation',val)]}
            history.append(dict(step=step,**losses)); print(history[-1]); model.train()
        if step==a.steps: break
        opt.zero_grad(); _,loss=model(*batch(train)); loss.backward(); opt.step()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    torch.save(dict(config=config,chars=chars,state=model.state_dict()),out/'model.pt')
    (out/'metrics.json').write_text(json.dumps(dict(seed=a.seed,device=device,parameters=sum(p.numel() for p in model.parameters()),seconds=time.time()-start,history=history),indent=2))
    model.eval(); sample=model.generate(torch.tensor([[0]],device=device),200)[0].tolist(); print(''.join(chars[i] for i in sample))
if __name__=='__main__': main()
