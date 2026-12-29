import json, math, numpy as np
def bins(idle):return min(5,idle//2) if idle<8 else (4 if idle<15 else 5)
def features(xs):
 s=f=a=0
 for x in xs:
  d=16+8*x; s=(s*(256-d)+51*x*d)//256
  d=96+16*x; f=(f*(256-d)+51*x*d)//256
  z=5-x; d=32+12*z; a=(a*(256-d)+51*z*d)//256
 def att(q, vals, reverse=False):
  keys=[6-v if reverse else v+1 for v in vals]
  w=[1<<((q*k)//8) for k in keys]
  return sum(wi*(5-v if reverse else v)*51 for wi,v in zip(w,vals))//sum(w)
 q0=xs[-1]+1; q1=6-xs[-1]
 a0=att(q0,xs); a1=att(q1,xs,True)
 q0=(q0+1+a0//51)//2; q1=(q1+1+a1//51)//2
 return [s,f,a,att(q0,xs),att(q1,xs,True),xs[0]*51,xs[-1]*51]
def sample(r, n, shift=False):
 X=[]; labels=[]; toks=[]
 for _ in range(n):
  y=int(r.integers(2)); idle=int(r.integers(18,60)); vals=[]
  if y:
   ev=int(r.integers(1,4 if not shift else 5))
   for j in range(8):
    if j==ev or (shift and j==ev+1 and r.random()<.22):idle=int(r.integers(0,2))
    else:idle+=2
    vals.append(bins(idle))
  else:
   idle=int(r.integers(0,5)) if not shift or r.random()<.75 else idle
   end=int(r.integers(2,4))
   for j in range(8):
    if j<=end and (r.random()<(.85 if not shift else .65) or j==end): idle=int(r.integers(0,2))
    else: idle+=2
    vals.append(bins(idle))
  X.append(features(vals)); labels.append(y); toks.append(vals)
 return np.array(X,dtype=np.float64),np.array(labels),toks
def acc(x,y,w,b,threshold):
 p=(x@w+b)>=threshold
 eligible=x[:,-1]>=204
 return dict(n=len(y),acc=float(np.mean(p==y)),eligible=int(eligible.sum()),eligible_negative=int((eligible&(y==0)).sum()),eligible_false_early=int((eligible&(y==0)&p).sum()),eligible_positive=int((eligible&(y==1)).sum()),eligible_true_early=int((eligible&(y==1)&p).sum()))
X,y,_=sample(np.random.default_rng(123),12000)
Y,z,_=sample(np.random.default_rng(456),4000)
T,t,toks=sample(np.random.default_rng(789),4000)
U,u,utoks=sample(np.random.default_rng(999),4000,True)
x=X/255
w=np.zeros(x.shape[1]);b=0.
for i in range(1600):
 p=1/(1+np.exp(-np.clip(x@w+b,-35,35)))
 dw=x.T@(p-y)/len(y)+.0002*w
 db=np.mean(p-y);w-=.45*dw;b-=.45*db
# integer quantization of linear readout. Scores = sum coeff * (feature or complement).
q=np.rint(w*256).astype(int); ib=int(round(b*256*255))
score=Y@q+ib
# threshold based on calibration only; target false-early <=1%, can be zero benefit.
eligible=Y[:,-1]>=204
neg=score[eligible&(z==0)]
threshold=int(np.ceil(np.quantile(neg,.995)))+1
offset=sum(-int(v)*255 for v in q if v<0)
gate=threshold-ib+offset
rec={"weights":[int(v) for v in q],"bias":ib,"score_threshold":threshold,"unsigned_threshold":gate,"calibration":acc(Y,z,q,ib,threshold),"test":acc(T,t,q,ib,threshold),"shifted":acc(U,u,q,ib,threshold)}
print(json.dumps(rec,indent=2))
open("weights.json","w").write(json.dumps(rec,indent=2))
open("cases.json","w").write(json.dumps([{"tokens":v,"label":int(a),"score":int(np.dot(features(v),q)+ib),"allow":bool((np.dot(features(v),q)+ib)>=threshold and v[-1]>=4)} for v,a in list(zip(toks,t))[:128]+list(zip(utoks,u))[:128]]))
