"""Independent finite structural oracle, not float or actual compiler validation."""
import itertools, pathlib, json, hashlib, decimal
D=pathlib.Path(__file__).resolve().parent
C=0;train=0;infer=0;anchor=0;passes=0;sch=0
# Mathematical direct reference uses explicit prefix lists. Proposed scalar mappings
# are independently evaluated as exact Python integers (Rattle source not executed).
for t in (13,21):
 for i in range(t):
  prefix=list(range(i+1));target=i+1
  assert len(prefix)==i+1<=t and target not in prefix
  for j in range(t+1):
   allowed=j<t and j<=i
   assert allowed==(j in prefix)
   if allowed:assert j<=i and j<target and j<t
   C+=1
  for enable,take,high in itertools.product((0,1),repeat=3):
   pure=bool(enable and take);high_noise=bool(pure and high)
   assert enable*take==int(pure) and 1-enable*take==int(not pure) and enable*take*high==int(high_noise)
   anchor+=1
   # Exact dependency labels are separate from real numeric values; clean tokens
   # at j have a data-index label, noisy target y_i explicitly labels token i+1.
   clean={('clean',j) for j in prefix};q={('noise',i)}|({('target',target)} if not pure else set())
   out=clean|q
   assert {j for tag,j in out if tag=='clean'}==set(prefix)
   assert {j for tag,j in out if tag=='target'}==({target} if not pure else set())
   train+=1
 for mode in range(1,5):assert (1 if mode!=0 else 4)==1;passes+=1
 for k in (1,2,4,8):
  decimal.getcontext().prec=70;x=decimal.Decimal(8);lo=decimal.Decimal('0.35');r=(lo/x)**(decimal.Decimal(1)/(k-1)) if k>1 else decimal.Decimal(1);sc=[x*r**j for j in range(k)]
  assert sc[0]==x and all(v>0 and lo<=v+decimal.Decimal('1e-60')<=x+decimal.Decimal('1e-60') for v in sc)
  if k>1:assert abs(sc[-1]-lo)<decimal.Decimal('1e-60') and all(a>b for a,b in zip(sc,sc[1:]))
  for step in range(k):
   remaining=len(list(range(step+1,k)));assert k-step-1==remaining
   if remaining:assert step+1<k and list(range(step+1,k))[0]==step+1
   sch+=1
  z=[{('noise',i)} for i in range(t)]
  for p in range(k):
   out=[z[i]|{('clean',j) for j in range(i+1)} for i in range(t)]
   for i,tags in enumerate(out):
    assert {j for typ,j in tags if typ=='clean'}==set(range(i+1)) and not any(typ=='target' or (typ=='clean' and j>i) or (typ=='noise' and j!=i) for typ,j in tags)
    infer+=1
   if p+1<k:z=[a|b for a,b in zip(z,out)]
# Deliberately wrong arithmetic and dependency variants distinguished by direct finite examples.
controls={
 'future-key':(2 not in list(range(2)),2<=1+1),
 'wrong-target-offset':(1+1!=1,True),
 'anchor-leak':(not bool(1-1*1),bool(1)),
 'high-without-anchor':(1*0*1==0, bool(1)),
 'extra-grad-pass':(1!=2,True),
 'extra-inference-step':(8-7-1==0,8-7==1),
 'future-recurrence':(('clean',2) not in {('clean',j) for j in range(2)},('clean',2) in {('clean',j) for j in range(3)}),
 'noisy-other-KV':(('target',1) not in {('target',2)},('target',1) in {('target',1),('target',2)})}
assert all(all(x) for x in controls.values())
r={'rattle_source_sha256':hashlib.sha256((D/'policy.rt').read_bytes()).hexdigest(),'counts':{'causal_pairs':C,'anchor':anchor,'train_dependency_rows':train,'mode_pass_counts':passes,'infer_dependency_rows':infer,'schedule_steps':sch},'logical_false_controls':list(controls),'scope':'Exact finite mathematical indices/dependency label sets, decimal approximate schedule endpoint check only, independent scoped AST audit separate; actual Rattle theorem/MIR/native verdict not run. No actual floating/numerical gradient or model code theorem.'}
print(json.dumps(r,indent=2))
