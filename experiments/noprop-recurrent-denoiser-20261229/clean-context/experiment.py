"""Independent toy AR Transformer, diffusion/no-prop-inspired objective ablation.
No target tokens provided to inference. One gradient-bearing shared block per denoising update.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1";os.environ["OMP_NUM_THREADS"]="1"
import numpy as np, time, json, pathlib, copy, argparse
from math import sqrt
V=8; W=24; B=24; T=13; LONG=21; SEEDS=(421,422,423); MODES=("BPTT4","DB-CE","NoProp-MSE","Hybrid","Hybrid-Anchor")
BUDGET=1200; SECONDS=8.
def norm(x):
 a=x-x.mean(-1,keepdims=True); inv=1/np.sqrt(np.mean(a*a,-1,keepdims=True)+1e-5); return a*inv,inv
def nb(g,z,inv):return inv*(g-g.mean(-1,keepdims=True)-z*(g*z).mean(-1,keepdims=True))
def softmax(x):
 q=np.exp(x-x.max(-1,keepdims=True));return q/q.sum(-1,keepdims=True)
def mg(x,g):return x.reshape(-1,x.shape[-1]).T@g.reshape(-1,g.shape[-1])
def pos(t,d,dtype):
 z=np.arange(t)[:,None]/(10000**(np.arange(0,d,2)[None,:]/d));p=np.empty((t,d));p[:,::2]=np.sin(z);p[:,1::2]=np.cos(z);return (p*.2).astype(dtype)
class Net:
 def __init__(self,seed,d=W,dtype=np.float32):
  self.d=d; self.dtype=dtype;r=np.random.default_rng(seed)
  def n(s,a):return (r.standard_normal(s)*a).astype(dtype)
  self.p={"E":n((V+2,d),.25),"Q":n((d,d),d**-.5),"K":n((d,d),d**-.5),"V":n((d,d),d**-.5),"O":n((d,d),.4*d**-.5),"A":n((d,2*d),d**-.5),"B":n((2*d,d),.4*(2*d)**-.5),"head":n((d,V),d**-.5)}
 def forward(self,ids,k=1,z=None,sigma=None,cache=False):
  p=self.p; d=self.d; t=ids.shape[1];mask=np.triu(np.ones((t,t),bool),1)
  x=p["E"][ids]+pos(t,d,self.dtype)[None,:,:]
  clean=x.copy();cy,ci=norm(clean)
  if z is not None:
   x[:,:,:V]+=z/np.sqrt(1+sigma[:,None,None]**2);x[:,:,V]+=np.log(sigma)[:,None]
  h=x;tape=[]
  for j in range(k):
   v=h+(0.15*x if j else 0)
   y,iv=norm(v);q=y@p["Q"];key=cy@p["K"];vv=cy@p["V"]
   s=(q@key.transpose(0,2,1))*d**-.5;s[:,mask]=-1e9
   a=softmax(s);u=a@vv;w=v+u@p["O"];f,fi=norm(w);a1=f@p["A"];m=np.maximum(a1,0);h=w+m@p["B"]
   if cache:tape.append((y,iv,cy,ci,q,key,vv,a,u,f,fi,a1,m))
  out,oi=norm(h);logits=out@p["head"]
  return logits,(tape,out,oi,ids) if cache else None
 def lossgrad(self,ids,ans,mode,z=None,sigma=None):
  k=4 if mode=="BPTT4" else 1
  logits,ca=self.forward(ids,k,z,sigma,True);p=self.p;prob=softmax(logits)
  # seed tokens (t=1..4) are unpredictable; all models train and score t>=5.
  mask=np.zeros(prob.shape[:-1],self.dtype);mask[:,4:]=1;mask/=mask.sum()
  target=np.eye(V,dtype=self.dtype)[ans]; ce=-np.sum(mask*np.log(np.sum(prob*target,-1)+1e-30))
  err=prob-target;ms=np.sum(mask*np.sum(err*err,-1))
  cew,mw=(0.,1.) if mode=="NoProp-MSE" else ((1.,1.) if mode in ("Hybrid","Hybrid-Anchor") else (1.,0.))
  loss=cew*ce+mw*ms
  g=mask[:,:,None]*(cew*err+mw*2*prob*(err-(err*prob).sum(-1,keepdims=True)))
  tape,out,oi,ids=ca; grad={k:np.zeros_like(v) for k,v in p.items()}
  grad["head"]=mg(out,g);gh=nb(g@p["head"].T,out,oi);gx=np.zeros_like(gh)
  for j in range(len(tape)-1,-1,-1):
   y,iv,cy,ci,q,key,vv,a,u,f,fi,a1,m=tape[j]
   grad["B"]+=mg(m,gh);ga=(gh@p["B"].T)*(a1>0);grad["A"]+=mg(f,ga)
   gw=gh+nb(ga@p["A"].T,f,fi);grad["O"]+=mg(u,gw);gu=gw@p["O"].T
   da=gu@vv.transpose(0,2,1);gv=a.transpose(0,2,1)@gu
   ds=a*(da-(da*a).sum(-1,keepdims=True))*self.d**-.5
   gq=ds@key;gk=ds.transpose(0,2,1)@q
   grad["Q"]+=mg(y,gq);grad["K"]+=mg(cy,gk);grad["V"]+=mg(cy,gv)
   gx+=nb(gk@p["K"].T+gv@p["V"].T,cy,ci)
   gh=gw+nb(gq@p["Q"].T,y,iv)
   if j:gx+=.15*gh
  gx+=gh;np.add.at(grad["E"],ids,gx)
  return float(loss),grad
# 8192 unique keys (mode and 4 random seeds); heldout distinct exact keys.
def sequences(keys,n):
 out=np.empty((len(keys),n+1),np.int64)
 mode=keys//4096;raw=keys%4096
 out[:,0]=V+mode
 for j in range(1,5):out[:,j]=(raw//(V**(j-1)))%V
 for j in range(5,n+1):
  # Two periodic grammars with offset. Next token depends on lag2/lag3, not the target.
  out[:,j]=(np.where(mode==0,out[:,j-2]+1,out[:,j-3]+2))%V
 return out[:,:-1],out[:,1:]
def data(seed):
 p=np.random.default_rng(seed+999).permutation(8192)
 return sequences(p[:6000],T),sequences(p[6000:6512],T),sequences(p[6512:7024],LONG),p
def noise(y,r,dtype):
 s=np.exp(r.uniform(np.log(.35),np.log(8),len(y))).astype(dtype)
 z=np.eye(V,dtype=dtype)[y]+s[:,None,None]*r.standard_normal(y.shape+(V,)).astype(dtype)
 return z,s
def anchored(y,r,dtype):
 z,s=noise(y,r,dtype);take=r.random(len(y))<.5;high=take&(r.random(len(y))<.5);s[high]=8.
 z[take]=s[take,None,None]*r.standard_normal((take.sum(),)+y.shape[1:]+(V,)).astype(dtype)
 return z,s
def predict(net,ids,mode,k,seed):
 if mode in ("AR","BPTT4"):return softmax(net.forward(ids,k)[0])
 r=np.random.default_rng(seed)
 schedule=np.geomspace(8,.35,k) if k>1 else np.array([8.])
 z=(r.standard_normal(ids.shape+(V,))*schedule[0]).astype(net.dtype)
 for i,s in enumerate(schedule):
  pr=softmax(net.forward(ids,1,z,np.full(len(ids),s,net.dtype))[0])
  if i+1<k:z=z+(1-schedule[i+1]/s)*(pr-z)
 return pr
def evaluate(net,ds,mode,seed,k):
 x,y=ds;n=0;right=0;nll=0.;seq=0
 for i in range(0,len(x),64):
  xx=x[i:i+64];yy=y[i:i+64,4:];pr=predict(net,xx,mode,k,seed+i)[:,4:];ok=pr.argmax(-1)==yy
  right+=int(ok.sum());seq+=int(ok.all(-1).sum());n+=yy.size;nll+=float(-np.log(np.take_along_axis(pr,yy[:,:,None],axis=-1)+1e-30).sum())
 return {"acc":right/n,"correct":right,"n":n,"nll":nll/n,"sequence_exact":seq/len(x)}
def checks():
 x,y=sequences(np.array([12,4136]),8);r=np.random.default_rng(1201);checks={}
 for m in MODES:
  net=Net(5,d=16,dtype=np.float64);z,s=(noise(y,r,np.float64) if m not in ("AR","BPTT4") else (None,None));l,g=net.lossgrad(x,y,m,z,s);errs=[]
  for key,w in net.p.items():
   for _ in range(3):
    idx=tuple(r.integers(dim) for dim in w.shape);old=w[idx]
    w[idx]=old+1e-5;a=net.lossgrad(x,y,m,z,s)[0]
    w[idx]=old-1e-5;b=net.lossgrad(x,y,m,z,s)[0];w[idx]=old
    e=g[key][idx];errs.append(abs((a-b)/2e-5-e)/max(1,abs(e)))
  assert max(errs)<2e-5,(m,max(errs))
  xp=x.copy();xp[:,6:]=(xp[:,6:]+1)%V
  zz=None if z is None else z.copy()
  if zz is not None:zz[:,6:]+=10
  a=net.forward(x,4 if m=="BPTT4" else 1,z,s)[0]
  b=net.forward(xp,4 if m=="BPTT4" else 1,zz,s)[0]
  assert np.array_equal(a[:,:6],b[:,:6]),m
  if z is not None:
   _,ca=net.forward(x,1,z,s,True)
   z2=z+1.25
   _,cb=net.forward(x,1,z2,s,True)
   assert np.array_equal(ca[0][0][5],cb[0][0][5]) and np.array_equal(ca[0][0][6],cb[0][0][6])
  checks[m]={"gradient_n":len(errs),"max_scaled_error":max(errs),"causal_prefix_exact":True,"clean_key_value_noise_invariant":z is not None}
 return checks
def run(seed,mode,train,test,ood):
 net=Net(seed);p=net.p;mom={k:np.zeros_like(v) for k,v in p.items()};var=copy.deepcopy(mom)
 r=np.random.default_rng(seed+100);nr=np.random.default_rng(seed+200);calls=4 if mode=="BPTT4" else 1
 target=BUDGET//calls;sec=0.;step=0;timed=False;l=[]
 while step<target or not timed:
  t=time.perf_counter();ix=r.integers(len(train[0]),size=B);x,y=(a[ix] for a in train)
  z,s=((anchored if mode=="Hybrid-Anchor" else noise)(y,nr,net.dtype) if mode not in ("AR","BPTT4") else (None,None))
  loss,g=net.lossgrad(x,y,mode,z,s);step+=1;gn=sqrt(sum(float(np.sum(v*v)) for v in g.values()))
  if gn>1:g={k:v/gn for k,v in g.items()}
  for k in p:
   mom[k]*=.9;mom[k]+=.1*g[k];var[k]*=.999;var[k]+=.001*g[k]*g[k]
   p[k]-=.002*(mom[k]/(1-.9**step))/(np.sqrt(var[k]/(1-.999**step))+1e-8)
  l.append(loss);sec+=time.perf_counter()-t
  assert np.isfinite(loss)
  tags=[]
  if step==target:tags.append("equal_block_calls")
  if not timed and sec>=SECONDS:tags.append("equal_time");timed=True
  if tags:
   name=f"{mode}-{seed}-{'-'.join(tags)}.npz";np.savez(name,**p)
   ks=(1,) if mode=="AR" else ((4,) if mode=="BPTT4" else (1,2,4,8))
   row={"mode":mode,"seed":seed,"tags":tags,"steps":step,"seconds":sec,"fwd_block_calls":step*B*calls,"bwd_block_calls":step*B*calls,"train_target_tokens":step*B*(T-4),"params":sum(a.size for a in p.values()),"last50_objective":float(np.mean(l[-50:])),"checkpoint":name,"eval":{str(k):{"ID":evaluate(net,test,mode,seed+301,k),"long":evaluate(net,ood,mode,seed+302,k)} for k in ks}}
   print(json.dumps(row,allow_nan=False),flush=True)
if __name__=="__main__":
 print(json.dumps({"checks":checks(),"budget":BUDGET,"seconds":SECONDS,"seeds":SEEDS,"params":sum(x.size for x in Net(0).p.values()),"modes":MODES,"data":"8-token 2 grammar lag2+1 vs lag3+2, exact keys disjoint, T13 train/T21 length OOD; predicts only t>=5; noise input at train and independent seeded noise at eval"}),flush=True)
 for i,seed in enumerate(SEEDS):
  tr,te,ood,keys=data(seed);assert len(set(keys[:7024]))==7024
  for m in MODES[i:]+MODES[:i]:run(seed,m,tr,te,ood)
