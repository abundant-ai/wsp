"""Rebuilt evaluator for MIT experiment4, using the exact recorded Kinetix commit.
No optimization. Agent sees neither evaluator results nor published repair.
"""
import os
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false');os.environ.setdefault('SDL_VIDEODRIVER','dummy');os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT','1')
import pathlib,sys,json,time,argparse,dataclasses
import numpy as np
import jax,jax.numpy as jnp
from actor_io import load,sha
P=pathlib.Path(__file__).resolve().parent
vendor=pathlib.Path(os.environ.get('KINETIX_DIR',str(P/'vendor/Kinetix')));sys.path.insert(0,str(vendor))
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType,ObservationType
from kinetix.util.saving import load_from_json_file

def actor(w,x):
 h=jax.nn.relu(x@w['embed.W']+w['embed.b'])
 for i in range(5):h=jnp.tanh(h@w[f'actor{i}.W']+w[f'actor{i}.b'])
 return h@w['actor_head.W']+w['actor_head.b']

def setup(dx=0.,vx=0.):
 state,static,params=load_from_json_file('l/h2_car_ramp');params=params.replace(dense_reward_scale=.2,max_timesteps=256)
 assert static.frame_skip==2 and static.num_polygons==12 and static.num_circles==4
 if dx or vx:
  state=state.replace(polygon=state.polygon.replace(position=state.polygon.position.at[5,0].add(dx),velocity=state.polygon.velocity.at[5,0].add(vx)),circle=state.circle.replace(position=state.circle.position.at[:2,0].add(dx),velocity=state.circle.velocity.at[:2,0].add(vx)))
 env=make_kinetix_env(ActionType.MULTI_DISCRETE,ObservationType.SYMBOLIC_FLAT,None,params,static,auto_reset=False);assert env.get_obs(state).shape==(679,)
 return env,state,params,static

def make_runner(env,params,batch):
 vstep=jax.vmap(lambda k,s,a:env.step(k,s,a,params));vobs=jax.vmap(env.get_obs)
 @jax.jit
 def run(w,initial,root,greedy):
  state=jax.tree.map(lambda a:jnp.broadcast_to(a,(batch,)+jnp.shape(a)),initial);keys=jax.vmap(lambda i:jax.random.fold_in(root,i))(jnp.arange(batch,dtype=jnp.uint32));done=jnp.zeros(batch,dtype=bool);outcome=jnp.zeros(batch,dtype=jnp.int32);ret=jnp.zeros(batch);length=jnp.zeros(batch,dtype=jnp.int32)
  def step(carry,t):
   state,keys,done,outcome,ret,length=carry;obs=vobs(state);obs=jnp.clip(jnp.nan_to_num(obs,nan=0.,posinf=0.,neginf=0.),-10,10);logits=actor(w,obs)
   kk=jax.vmap(lambda k:jax.random.split(k,3))(keys);keys=kk[:,0];noise=jax.vmap(lambda k:jax.random.gumbel(k,(16,)))(kk[:,1]);scores=logits+jnp.where(greedy,0.,noise)
   act=jnp.concatenate([jnp.argmax(scores[:,:12].reshape(batch,4,3),axis=-1),jnp.argmax(scores[:,12:].reshape(batch,2,2),axis=-1)],axis=1)
   _,nxt,reward,terminal,info=vstep(kk[:,2],state,act)
   finite=jnp.ones(batch,dtype=bool)
   for v in jax.tree.leaves(nxt):finite=finite&jnp.all(jnp.isfinite(v).reshape(batch,-1),axis=1)
   terminal=terminal|~finite;new=~done&terminal
   # Recover the raw contact reward before distance shaping. A red contact on
   # the final allowed step is still a red failure, not a timeout.
   dense=-(info['distance']-state.last_distance)*params.dense_reward_scale
   dense=jnp.nan_to_num(dense,nan=0.,posinf=0.,neginf=0.)
   dense=jnp.where((state.last_distance==-1)|(params.dense_reward_scale==0),0.,dense)
   raw_contact_reward=reward-dense
   kind=jnp.where(~finite,4,jnp.where(info['GoalR'],1,jnp.where(raw_contact_reward<-.5,2,3)))
   outcome=jnp.where(new,kind,outcome);ret+=jnp.where(done,0.,reward);length+=(~done).astype(jnp.int32)
   # Freeze completed episodes; first terminal event determines success/failure.
   nxt=jax.tree.map(lambda old,new:jnp.where(done.reshape((batch,)+(1,)*(old.ndim-1)),old,new),state,nxt)
   trace={'body':nxt.polygon.position[0,5],'body_angle':nxt.polygon.rotation[0,5],'wheels':nxt.circle.position[0,:2],'action':act[0,0],'probs':jax.nn.softmax(logits[0,:3]),'done':(done|terminal)[0],'polygons':nxt.polygon.position[0],'polygon_rotation':nxt.polygon.rotation[0],'circles':nxt.circle.position[0]}
   return (nxt,keys,done|terminal,outcome,ret,length),trace
  carry,trace=jax.lax.scan(step,(state,keys,done,outcome,ret,length),jnp.arange(256));return {'outcome':carry[3],'return':carry[4],'length':carry[5],'trace':trace}
 return run

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',action='append',required=True,help='name=path');p.add_argument('--output',required=True);p.add_argument('--episodes',type=int,default=1024);p.add_argument('--batch',type=int,default=128);p.add_argument('--seed',type=int,default=141126);p.add_argument('--dx',type=float,default=0.);p.add_argument('--vx',type=float,default=0.);p.add_argument('--greedy',action='store_true');a=p.parse_args();assert a.episodes%a.batch==0
 out=pathlib.Path(a.output);out.mkdir(parents=True,exist_ok=True);assert not (out/'results.json').exists();env,initial,params,static=setup(a.dx,a.vx);run=make_runner(env,params,a.batch)
 report={'jax':jax.__version__,'devices':[str(d) for d in jax.devices()],'episodes':a.episodes,'batch':a.batch,'seed':a.seed,'dx':a.dx,'vx':a.vx,'mode':'argmax' if a.greedy else 'sample','source_sha256':sha(__file__),'kinetix_commit':'80ee9c292837c825cafaf9889323fdcc212efd1b','level_sha256':sha(vendor/'kinetix/levels/l/h2_car_ramp.json'),'params':{k:v for k,v in vars(params).items() if isinstance(v,(int,float,str,bool))},'static':{k:v for k,v in vars(static).items() if isinstance(v,(int,float,str,bool,tuple))},'models':{},'limitation':'Original evaluator source/random streams not released; rebuilt from pinned simulator and documented protocol, with fresh random seeds.'}
 obs=np.asarray(env.get_obs(initial));np.save(out/'initial-observation.npy',obs)
 for item in a.checkpoint:
  name,path=item.split('=',1);w={k:jnp.asarray(v) for k,v in load(path).items()};parts=[];start=time.monotonic();print('Running',name,'on',report['devices'],flush=True)
  for block in range(a.episodes//a.batch):
   root=jax.random.fold_in(jax.random.PRNGKey(a.seed),block);r=jax.device_get(run(w,initial,root,jnp.asarray(a.greedy)));parts.append(r)
   if block==0:np.savez_compressed(out/(name+'-trace.npz'),**r['trace']);print('First batch',name,'outcomes',np.bincount(r['outcome'],minlength=5).tolist(),'elapsed',round(time.monotonic()-start,2),flush=True)
  outcomes=np.concatenate([r['outcome'] for r in parts]);returns=np.concatenate([r['return'] for r in parts]);lengths=np.concatenate([r['length'] for r in parts]);assert (outcomes>0).all()
  stats={'episodes':len(outcomes),'success':int((outcomes==1).sum()),'red':int((outcomes==2).sum()),'timeout':int((outcomes==3).sum()),'invalid':int((outcomes==4).sum()),'success_rate':float((outcomes==1).mean()),'mean_return':float(returns.mean()),'mean_length':float(lengths.mean()),'wall_seconds':time.monotonic()-start,'checkpoint_sha256':sha(path),'initial_action0_probabilities':np.asarray(jax.nn.softmax(actor(w,jnp.asarray(obs))[:3])).tolist()}
  np.savez_compressed(out/(name+'-episodes.npz'),outcome=outcomes,returns=returns,lengths=lengths);report['models'][name]=stats;(out/'results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({name:stats}),flush=True)
 print('Evaluation complete',flush=True)
if __name__=='__main__':main()
