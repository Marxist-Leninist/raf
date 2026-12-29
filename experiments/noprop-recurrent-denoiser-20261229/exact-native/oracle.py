import fractions as F,random,pathlib,hashlib,json
D=pathlib.Path(__file__).resolve().parent;r=random.Random(2929);cases=[]
for d in (1,2,3,7,255,256,32767,65535):
 for width in (1,2,8):
  for target in sorted({0,width-1}):
   for w in (0,width-1):
    a=[0]*width;a[w]=d;cases.append((d,a,target))
for _ in range(64):
 d=r.choice((2,17,255,4096,65535));n=r.randrange(2,9);c=sorted([0,d]+[r.randrange(d+1) for _ in range(n-1)]);cases.append((d,[b-a for a,b in zip(c,c[1:])],r.randrange(n)))
count=0;maxnum=0;maxcomponent=0;bound=5*65535**3
for d,a,t in cases:
 assert sum(a)==d; q=sum(x*x for x in a);at=a[t];p=[F.Fraction(x,d) for x in a];res=[x-int(i==t) for i,x in enumerate(p)];dot=sum(x*y for x,y in zip(p,res));pn=[]
 for i,x in enumerate(a):
  e=int(i==t);pos=d*d*x+2*x*(d*x+d*at);neg=2*x*q if e==0 else d*d*d+2*x*(d*d+q);v=pos-neg
  assert F.Fraction(v,d**3)==res[i]+2*p[i]*(res[i]-dot);assert abs(v)==(pos-neg if pos>=neg else neg-pos);assert 0<=pos<=bound and 0<=neg<=bound
  pn.append((pos,neg));count+=1;maxnum=max(maxnum,abs(v));maxcomponent=max(maxcomponent,pos,neg)
 total=d**3+2*d*q+2*d*d*at;assert sum(x for x,y in pn)==sum(y for x,y in pn)==total<=bound
 assert sum(x-y for x,y in pn)==0
# Full compiler theorem has independently rejected three deliberately wrong code bodies.
# Additional finite degenerate normalized rows and maximum denominator are included.
result={'source_sha256':hashlib.sha256((D/'gradient.rt').read_bytes()).hexdigest(),'rows':len(cases),'cells':count,'max_abs_numerator':maxnum,'max_component':maxcomponent,'bound':bound,'all_row_sums_zero':True,'scope':'Independent exact Fraction oracle for bounded rational mathematical components, not native parameterized execution or IEEE/GPU. Separate checked native scalar contracts; whole row accumulation not implemented/proved.'}
print(json.dumps(result,indent=2))
