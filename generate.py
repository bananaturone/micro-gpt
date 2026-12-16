import argparse
import torch
from model import GPT
p=argparse.ArgumentParser(); p.add_argument('--checkpoint',default='runs/model.pt'); p.add_argument('--prompt',default=''); p.add_argument('--tokens',type=int,default=200); p.add_argument('--temperature',type=float,default=.8)
if __name__=='__main__':
    a=p.parse_args(); ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True); m=GPT(**ck['config']); m.load_state_dict(ck['state']); m.eval(); chars=ck['chars']; ids={c:i for i,c in enumerate(chars)}
    if any(c not in ids for c in a.prompt): p.error('prompt contains unknown characters')
    x=torch.tensor([[ids[c] for c in a.prompt] or [0]]); print(''.join(chars[i] for i in m.generate(x,a.tokens,a.temperature)[0].tolist()))
