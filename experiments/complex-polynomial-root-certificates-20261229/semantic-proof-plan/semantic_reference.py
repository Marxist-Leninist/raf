#!/usr/bin/env python3
"""Independent finite exact-Q(i) semantic oracle for PR #1216; not a native Rattle proof."""
from fractions import Fraction as F
from math import comb
from random import Random
import json
Z=(F(0),F(0)); O=(F(1),F(0))
def g(x,y=0):return F(x),F(y)
def add(a,b):return (a[0]+b[0],a[1]+b[1])
def neg(a):return (-a[0],-a[1])
def sub(a,b):return add(a,neg(b))
def mul(a,b):return (a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0])
def scale(a,k):return (a[0]*k,a[1]*k)
def gp(a,n):
 r=O
 for _ in range(n):r=mul(r,a)
 return r
def gs(xs):
 r=Z
 for a in xs:r=add(r,a)
 return r
def eval_spec(p,z):return gs(mul(a,gp(z,i)) for i,a in enumerate(p))
def eval_loop(p,z,mut=False):
 v=Z
 for i in range(len(p)-1,-1,-1):
  if mut and i==0:continue
  v=add(mul(v,z),p[i])
 return v
def shift_spec(p,m):
 return [gs(scale(mul(p[j],gp(m,j-k)),comb(j,k)) for j in range(k,len(p))) for k in range(len(p))]
def shift_loop(p,m,mut=False):
 co=[]
 for a in reversed(p):
  n=[Z]*(len(co)+1)
  for i,c in enumerate(co):
   n[i]=add(n[i],mul(m,c));n[i+1]=add(n[i+1],neg(c) if mut else c)
  n[0]=add(n[0],a);co=n
 return co
def pmul(a,b):
 if not a or not b:return []
 return [gs(mul(a[i],b[k-i]) for i in range(len(a)) if 0<=k-i<len(b)) for k in range(len(a)+len(b)-1)]
def ip(x):return x,x
def ia(a,b):return a[0]+b[0],a[1]+b[1]
def isub(a,b):return a[0]-b[1],a[1]-b[0]
def imul(a,b):
 v=[x*y for x in a for y in b];return min(v),max(v)
def ih(p,z):
 vr=vi=ip(F(0));zr,zi=z
 for cr,ci in reversed(p):
  wr=ia(isub(imul(vr,zr),imul(vi,zi)),ip(cr))
  wi=ia(ia(imul(vr,zi),imul(vi,zr)),ip(ci));vr,vi=wr,wi
 return vr,vi
def box(a,b):return tuple((min(x,y),max(x,y)) for x,y in zip(a,b))
def excl(a):return any(lo>0 or hi<0 for lo,hi in a)
def contains(box,z):return all(lo<=x<=hi for (lo,hi),x in zip(box,z))
def edge(a,b,t):return add(a,scale(sub(b,a),t))
def enc_loop(p,a,b):
 z=box(a,b);direct=ih(p,z)
 if excl(direct):return direct
 m=scale(add(a,b),F(1,2));d=tuple((lo-x,hi-x) for (lo,hi),x in zip(z,m))
 sh=ih(shift_loop(p,m),d)
 out=tuple((max(x[0],y[0]),min(x[1],y[1])) for x,y in zip(direct,sh))
 assert all(l<=u for l,u in out)
 return out
def bernstein_box(p,a,b):
 """Independent hull of exact Bernstein coefficients of P(a+(b-a)t)."""
 n=len(p)-1
 power=[gs(scale(mul(mul(p[j],gp(a,j-k)),gp(sub(b,a),k)),comb(j,k)) for j in range(k,n+1)) for k in range(n+1)]
 coeff=[gs(scale(power[j],F(comb(i,j),comb(n,j))) for j in range(i+1)) for i in range(n+1)]
 return tuple((min(z[d] for z in coeff),max(z[d] for z in coeff)) for d in range(2))
def ray_spec(a,b):
 y0=a[1];y1=b[1]
 if y0<=0<y1 or y1<=0<y0:
  t=-y0/(y1-y0);x=edge(a,b,t)[0]
  if x>0:return 1 if y0<=0<y1 else -1
 return 0
def ray_loop(a,b,mut=False):
 d=a[0]*b[1]-a[1]*b[0]
 if (a[1]<0 if mut else a[1]<=0) and b[1]>0 and d>0:return 1
 if (b[1]<0 if mut else b[1]<=0) and a[1]>0 and d<0:return -1
 return 0
def corners(r):
 x0,x1,y0,y1=r
 return [g(x0,y0),g(x1,y0),g(x1,y1),g(x0,y1),g(x0,y0)]
def partition(p,r):
 cs=corners(r);edges=[]
 for a,b in zip(cs,cs[1:]):
  todo=[(F(0),F(1),0)];ts=[F(0)]
  while todo:
   l,u,d=todo.pop();x=edge(a,b,l);y=edge(a,b,u)
   # Separate stronger/different independent enclosure and source-loop enclosure.
   if excl(bernstein_box(p,x,y)) and excl(enc_loop(p,x,y)):
    ts.append(u)
   else:
    if d>=16:raise ValueError("unqualified boundary")
    m=(l+u)/2;todo.extend([(m,u,d+1),(l,m,d+1)])
  edges.append(ts)
 return edges
def contour_spec(p,r,edges,mut=False):
 if len(edges)!=4:return None
 cs=corners(r);count=0
 for a,b,ts in zip(cs,cs[1:],edges):
  if len(ts)<2 or ts[0]!=0 or ts[-1]!=1:return None
  for l,u in zip(ts,ts[1:]):
   if not 0<=l<u<=1:return None
   x=edge(a,b,l);y=edge(a,b,u)
   if not excl(bernstein_box(p,x,y)):return None
   za,zb=eval_spec(p,x),eval_spec(p,y)
   count+=ray_loop(za,zb,True) if mut else ray_spec(za,zb)
 return count if count>=0 else None
def contour_loop(p,r,edges):
 if len(edges)!=4:return None
 count=0;cs=corners(r)
 for a,b,ts in zip(cs,cs[1:],edges):
  if len(ts)<2 or ts[0]!=0 or ts[-1]!=1:return None
  for l,u in zip(ts,ts[1:]):
   if not 0<=l<u<=1:return None
   x,y=edge(a,b,l),edge(a,b,u)
   if not excl(enc_loop(p,x,y)):return None
   count+=ray_loop(eval_loop(p,x),eval_loop(p,y))
 return count if count>=0 else None
def makepoly(roots):
 p=[O]
 for z in roots:p=pmul(p,[neg(z),O])
 return p
def in_open(r,z):return r[0]<z[0]<r[1] and r[2]<z[1]<r[3]
def disjoint(a,b):return a[1]<=b[0] or b[1]<=a[0] or a[3]<=b[2] or b[3]<=a[2]
def certify_known(raw_roots,boxes):
 # Test-fixture known factors independent of Euclidean code; no general verifier claim.
 distinct=list(dict.fromkeys(raw_roots));sf=makepoly(distinct)
 if len(boxes)!=len(distinct):return False
 for i,(r,edges,assigned,m) in enumerate(boxes):
  if not 0<r[1]-r[0]<=F(1,4) or not 0<r[3]-r[2]<=F(1,4):return False
  if any(not disjoint(r,b[0]) for b in boxes[:i]):return False
  if assigned not in distinct or raw_roots.count(assigned)!=m:return False
  if contour_spec(sf,r,edges)!=1 or not in_open(r,assigned):return False
 return sum(x[3] for x in boxes)==len(raw_roots)
def main():
 rng=Random(1216);res={}
 eval_n=shift_n=point_n=ray_n=0
 for _ in range(56):
  p=[g(F(rng.randint(-5,5),rng.randint(1,5)),F(rng.randint(-5,5),rng.randint(1,5))) for _ in range(rng.randint(1,8))]
  a=g(F(rng.randint(-4,4),3),F(rng.randint(-4,4),3));b=g(F(rng.randint(-4,4),3),F(rng.randint(-4,4),3))
  assert eval_loop(p,a)==eval_spec(p,a);eval_n+=1
  sh=shift_loop(p,a);assert sh==shift_spec(p,a);shift_n+=len(sh)
  assert eval_spec(sh,b)==eval_spec(p,add(a,b));shift_n+=1
  E=enc_loop(p,a,b);B=bernstein_box(p,a,b)
  for i in range(17):
   z=edge(a,b,F(i,16));v=eval_spec(p,z);assert contains(E,v) and contains(B,v);point_n+=1
  assert ray_loop(a,b)==ray_spec(a,b);ray_n+=1
 # Vertex and half-open adversarial controls.
 for ar in range(-2,3):
  for ai in range(-2,3):
   for br in range(-2,3):
    for bi in range(-2,3):
     a,b=g(ar,ai),g(br,bi)
     assert ray_loop(a,b)==ray_spec(a,b);ray_n+=1
 assert eval_loop([g(2),O],O,True)!=eval_spec([g(2),O],O)
 assert shift_loop([g(2),O],g(3),True)!=shift_spec([g(2),O],g(3))
 # Endpoints of z^2-1 on segment 0->2 both nonzero; interior root at 1.
 p=[g(-1),Z,O];a,b=g(0),g(2);assert eval_spec(p,a)!=Z and eval_spec(p,b)!=Z and eval_spec(p,g(1))==Z
 assert not excl(bernstein_box(p,a,b));assert not excl(enc_loop(p,a,b))
 assert ray_loop(g(1,0),g(1,1),True)!=ray_spec(g(1,0),g(1,1))
 count=segments=negatives=0
 for seed in range(7):
  distinct=[g(-2,0),g(0,1),g(2,-1)][:1+seed%3]
  rr=[z for j,z in enumerate(distinct) for _ in range(1+(seed+j)%3)]
  sf=makepoly(distinct);boxes=[]
  for z in distinct:
   r=(z[0]-F(1,8),z[0]+F(1,8),z[1]-F(1,8),z[1]+F(1,8))
   ep=partition(sf,r);assert contour_spec(sf,r,ep)==contour_loop(sf,r,ep)==1
   assert sum(in_open(r,x) for x in distinct)==1
   segments+=sum(len(x)-1 for x in ep);boxes.append((r,ep,z,rr.count(z)))
  assert certify_known(rr,boxes);count+=1
  assert not certify_known(rr,boxes[:-1]);negatives+=1
  bad=boxes.copy();r,ep,z,m=bad[0];bad[0]=(r,ep,z,m+1);assert not certify_known(rr,bad);negatives+=1
  bad=boxes.copy();bad[0]=(r,[[F(0),F(1),F(1)]]+ep[1:],z,m);assert not certify_known(rr,bad);negatives+=1
  if len(boxes)>1:
   bad=boxes.copy();bad[1]=bad[0];assert not certify_known(rr,bad);negatives+=1
 print(json.dumps({"scope":"exact rational Python semantic reference and transcribed loops, not native Rattle or formal completeness","evaluation_cases":eval_n,"shift_equalities":shift_n,"enclosure_point_checks":point_n,"ray_checks":ray_n,"constructed_known_root_certificates":count,"certified_segments":segments,"rejected_mutated_certificates":negatives,"concrete_false_controls":4},indent=2))
if __name__=="__main__":main()
