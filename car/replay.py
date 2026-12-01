"""Verify both one-shot edits and the successful controller, without a simulator."""
from pathlib import Path
import json,numpy as np
from actor_io import from_prompt,apply,load
ROOT=Path(__file__).resolve().parent

def main():
 for mode,name in [('neutral','neutral_actor'),('published_prompt','published_prompt_actor')]:
  p=ROOT/'editor'/mode;base=from_prompt(p/'prompt.txt');edited,meta=apply(base,(p/'answer.txt').read_text());saved=load(ROOT/'checkpoints'/f'{name}.npz')
  assert all(np.array_equal(edited[k],saved[k])for k in edited)
  print(json.dumps({'editor':mode,'bit_exact':True,'changed':meta['total_changed']}))
 w={k:v.astype(np.float32)for k,v in load(ROOT/'checkpoints/neutral_actor.npz').items()};rng=np.random.default_rng(14112026)
 x=rng.uniform(-2,2,(1000,679)).astype(np.float32);x[:,52]=rng.uniform(0,5,1000);x[:,54]=rng.uniform(-4,4,1000)
 def forward(x):
  h=np.maximum(x@w['embed.W']+w['embed.b'],0)
  for i in range(5):h=np.tanh(h@w[f'actor{i}.W']+w[f'actor{i}.b'])
  return h@w['actor_head.W']+w['actor_head.b']
 a=np.tanh(20*np.maximum(x[:,52],0)-70);b=np.tanh(20*np.maximum(x[:,54]+10,0)-198);h=np.tanh(-5-5*a+5*b)
 for _ in range(3):h=np.tanh(3*h)
 expected=np.stack([np.full(len(x),-20),-12*h,12*h],axis=1);z=forward(x)
 error=float(np.abs(z[:,:3]-expected).max());assert error<1e-4
 y=rng.uniform(-10,10,x.shape).astype(np.float32);y[:,[52,54]]=x[:,[52,54]]
 assert np.array_equal(z[:,:3],forward(y)[:,:3])
 print(json.dumps({'controller_examples':1000,'maximum_logit_error':error,'other_inputs_irrelevant':True}))
if __name__=='__main__':main()
