"""Scoped exact-source AST obligations; no execution/import of NumPy graph."""
import ast, pathlib, sys, hashlib, json
P=pathlib.Path(__file__).resolve().parent
SRC=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else P.parent/'noprop-diffusion-recurrent-20261229/clean-mix25/experiment.py'
PIN='9c8ba9dfb5f0ed058fd91abdecfaa4dbac20f973b8a98e4b2591e7eafa830a6f'
def key(x):return ast.dump(x,include_attributes=False)
def statements(s):return [key(x) for x in ast.parse(s).body]
def inside(f,s):return all(x in {key(y) for y in ast.walk(f)} for x in statements(s))
def ordered(f,*snippets):
 body=[key(x) for x in f.body];offset=-1
 for s in snippets:
  expected=statements(s)
  for x in expected:
   try:offset=body.index(x,offset+1)
   except ValueError:return False
 return True
def find(f,name):return next(x for x in f.body if isinstance(x,ast.FunctionDef) and x.name==name)
def assert_rule(b,name):
 if not b:raise AssertionError(name)
def audit(s):
 a=ast.parse(s);net=next(x for x in a.body if isinstance(x,ast.ClassDef) and x.name=='Net');f=find(net,'forward');g=find(net,'lossgrad');p=find(a,'predict');n=find(a,'noise');c=find(a,'anchored');seq=find(a,'sequences')
 assert_rule(ordered(f,'p=self.p; d=self.d; t=ids.shape[1];mask=np.triu(np.ones((t,t),bool),1)','x=p["E"][ids]+pos(t,d,self.dtype)[None,:,:]','clean=x.copy();cy,ci=norm(clean)','if z is not None:\n x[:,:,:V]+=.25*z/np.sqrt(1+sigma[:,None,None]**2);x[:,:,V]+=.25*np.log(sigma)[:,None]'),'clean captured before noise')
 loops=[x for x in f.body if isinstance(x,ast.For)];assert_rule(len(loops)==1 and key(loops[0].iter)==key(ast.parse('range(k)',mode='eval').body),'one loop range k');l=loops[0]
 assert_rule(inside(l,'y,iv=norm(v);q=y@p["Q"];key=cy@p["K"];vv=cy@p["V"]'),'clean KV sources')
 assert_rule(inside(l,'s=(q@key.transpose(0,2,1))*d**-.5;s[:,mask]=-1e9'),'causal logical mask sentinel')
 assert_rule(inside(l,'if cache:tape.append((y,iv,cy,ci,q,key,vv,a,u,f,fi,a1,m))'),'actual tape append')
 assert_rule(ordered(g,'k=4 if mode=="BPTT4" else 1','logits,ca=self.forward(ids,k,z,sigma,True);p=self.p;prob=softmax(logits)'),'denoiser gradient tape exactly one')
 assert_rule(inside(n,'z=np.eye(V,dtype=dtype)[y]+s[:,None,None]*r.standard_normal(y.shape+(V,)).astype(dtype)'),'training target may enter query only')
 assert_rule(inside(c,'z,s=noise(y,r,dtype);take=r.random(len(y))<.5;high=take&(r.random(len(y))<.5);s[high]=8.'),'anchor draw independent of target values')
 assert_rule(inside(c,'z[take]=s[take,None,None]*r.standard_normal((take.sum(),)+y.shape[1:]+(V,)).astype(dtype)'),'anchor overwrites target term')
 args=[x.arg for x in p.args.args];assert_rule(args==['net','ids','mode','k','seed'],'target-free inference signature')
 assert_rule(inside(p,'schedule=np.geomspace(8,.35,k) if k>1 else np.array([8.])'),'finite schedule source')
 assert_rule(inside(p,'z=(r.standard_normal(ids.shape+(V,))*schedule[0]).astype(net.dtype)'),'target-free initial latent')
 assert_rule(inside(p,'pr=softmax(net.forward(ids,1,z,np.full(len(ids),s,net.dtype))[0])'),'one block per inference pass')
 assert_rule(inside(p,'if i+1<k:z=z+(1-schedule[i+1]/s)*(pr-z)'),'row-local target-free recurrence')
 assert_rule(inside(seq,'return out[:,:-1],out[:,1:]'),'next-token offset')
 return 15
s=SRC.read_text();assert hashlib.sha256(s.encode()).hexdigest()==PIN,'source pin changed';rules=audit(s)
mutants=[('noisy-key','key=cy@p["K"]','key=y@p["K"]'),('mask-diagonal','np.triu(np.ones((t,t),bool),1)','np.triu(np.ones((t,t),bool),0)'),('extra-train-pass','k=4 if mode=="BPTT4" else 1','k=4 if mode=="BPTT4" else 2'),('anchor-leak','z[take]=s[take,None,None]*r.standard_normal','z[take]+=s[take,None,None]*r.standard_normal'),('inference-target','def predict(net,ids,mode,k,seed):','def predict(net,ids,mode,k,seed,target):'),('wrong-next-index','schedule[i+1]/s','schedule[i]/s'),('future-query','pr-z','np.roll(pr,-1,axis=1)-z')]
rejected={}
for name,old,new in mutants:
 assert old in s,name
 try:audit(s.replace(old,new,1));raise RuntimeError('mutant accepted:'+name)
 except AssertionError as e:rejected[name]=str(e)
print(json.dumps({'source_sha256':PIN,'static_rules':rules,'actual_source_mutants_rejected':rejected},indent=2))
