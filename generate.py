import argparse
import torch
from model import GPT
from modern import GPT as Modern
from baseline import GPT as Baseline

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',default='runs/best.pt'); p.add_argument('--prompt',default='The '); p.add_argument('--tokens',type=int,default=200); p.add_argument('--temperature',type=float,default=.8); p.add_argument('--top-k',type=int,default=40); p.add_argument('--seed',type=int,default=42); a=p.parse_args()
    torch.manual_seed(a.seed); torch.set_num_threads(2)
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True); m=({'v1':Baseline,'v2':GPT,'v3':Modern}[ck['architecture']])(**ck['config']); m.load_state_dict(ck['state']); m.eval()
    x=torch.tensor([list(a.prompt.encode('utf-8')) or [10]])
    if ck['architecture']!='v1': y=m.generate(x,a.tokens,a.temperature,a.top_k)
    else: y=m.generate(x,a.tokens,a.temperature)
    print(bytes(y[0].tolist()).decode('utf-8',errors='replace'))
if __name__=='__main__': main()
