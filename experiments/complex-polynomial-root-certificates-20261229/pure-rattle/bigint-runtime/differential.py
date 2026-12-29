import random,subprocess,math,json,sys,time
from fractions import Fraction
from pathlib import Path
b=Path(sys.argv[1]).resolve();rng=random.Random(20261229);cases=0;max_bits=0
def check(op,a,bv,expected):
 global cases,max_bits
 r=subprocess.run([str(b),op,str(a),str(bv)],capture_output=True,text=True,timeout=8)
 if expected is None:assert r.returncode==2 and not r.stdout,(op,r.returncode,r.stdout[:100],r.stderr[:300])
 else:assert r.returncode==0 and r.stdout.strip()==str(expected),(op,a,bv,expected,r.returncode,r.stdout[:100],r.stderr[:300])
 cases+=1
 for x in (a,bv):
  if isinstance(x,int):max_bits=max(max_bits,abs(x).bit_length())
start=time.monotonic()
vals=[0,1,2,(1<<64)-1,1<<64,(1<<128)-1,1<<256]
for a in vals:
 for c in vals:
  check('nadd',a,c,a+c);check('nmul',a,c,a*c);check('nsub',a,c,a-c if a>=c else None)
  check('ndiv',a,c,f"{a//c} {a%c}" if c else None);check('ngcd',a,c,math.gcd(a,c))
for bits in (1,31,63,64,65,127,128,129,255,256,512,1024,2048,4096):
 for i in range(3):
  a=rng.getrandbits(bits);c=rng.getrandbits(max(1,bits//2)) or 1
  check('nadd',a,c,a+c);check('nsub',a,c,a-c if a>=c else None);check('nmul',a,c,a*c);check('ndiv',a,c,f"{a//c} {a%c}");check('ngcd',a,c,math.gcd(a,c))
  x=-a if i&1 else a;y=-c if i&2 else c
  check('iadd',x,y,x+y);check('isub',x,y,x-y);check('imul',x,y,x*y);check('icmp',x,y,(x>y)-(x<y))
def fmt(q):return f'{q.numerator}/{q.denominator}'
for bits in (8,32,64,128,256,512):
 for i in range(4):
  a=Fraction(rng.getrandbits(bits)*(-1 if i&1 else 1),rng.getrandbits(bits) or 1)
  c=Fraction(rng.getrandbits(bits)*(-1 if i&2 else 1),rng.getrandbits(bits) or 1)
  x=fmt(a);y=fmt(c);check('qadd',x,y,fmt(a+c));check('qsub',x,y,fmt(a-c));check('qmul',x,y,fmt(a*c));check('qdiv',x,y,fmt(a/c) if c else None);check('qcmp',x,y,(a>c)-(a<c))
for op,a,c in [('nadd','-1','1'),('nadd','x','2'),('nadd','','0'),('qadd','1/0','1/2'),('qadd','1/2/3','5'),('qdiv','1','0'),('iadd','-','0')]:check(op,a,c,None)
out={'native_cli_cases':cases,'max_integer_input_bits':max_bits,'rational_input_bits_up_to':512,'seconds':round(time.monotonic()-start,3),'scope':'actual dynamic pure Rattle runtime, differential Python oracle; whole dynamic arithmetic not yet proved'}
Path('differential-receipt.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))

