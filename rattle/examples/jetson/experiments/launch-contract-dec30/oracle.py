import json,random
from pathlib import Path
N=4294967040;U32=1<<32;U64=(1<<64)-1
def grid(n):return 0 if n>N else (n+255)//256+1
def independent_grid(n):
 q,r=divmod(n,256);g=q+bool(r)+1
 return g if g*256<=U32 else 0
def bits_index(b,t):return ((b*256)%U32+t)%U32
def offsets(i):return 8*i,8*i+4,4*i
def buffers(c,ib,il,ob,ol):
 if c>N:return False
 n,m=8*c,4*c
 if il<n or ol<m or ib%4 or ob%4:return False
 if ib>U64-n or ob>U64-m:return False
 return c==0 or ib+n<=ob or ob+m<=ib
def ref_buffers(c,ib,il,ob,ol):
 a,b=ib+8*c,ob+4*c
 return independent_grid(c)>0 and il>=8*c and ol>=4*c and ib%4==ob%4==0 and max(a,b)<=U64 and (c==0 or max(ib,ob)>=min(a,b))
r=random.Random(81287);counts={k:0 for k in ('grid','lane','tails','inverse','offset','buffers','positive_buffers','negative_buffers','wrong_grid','wrong_tail','wrong_stride','wrong_overflow','wrong_overlap','wrong_alignment')}
cases=list(range(0,4097))+[N+i for i in range(-257,258)]+[U32-1,U32,U32+1,U64]+[r.randrange(0,U32+1000) for _ in range(10000)]
for n in cases:
 g=grid(n);assert g==independent_grid(n);counts['grid']+=1
 if g:
  assert n+256<=g*256<=n+511 and g*256<=U32
  for i in {0,max(0,n-1),n,min(g*256-1,n+1),g*256-1,r.randrange(g*256)}:
   b,t=divmod(i,256);assert b<g and t<256 and bits_index(b,t)==i
   counts['lane']+=1;counts['tails']+=i>=n
   if i<n:
    assert 256*b+t==i;counts['inverse']+=1
    a,c,d=offsets(i);assert a+4<=8*n and c+4<=8*n and d+4<=4*n;counts['offset']+=1
 assert not (n>N and g)
for n in (0,1,2,255,256,257,511,512,513,1023,1024,1025,4095,4096):
 g=grid(n);seen=[]
 for b in range(g):
  for t in range(256):
   i=bits_index(b,t);seen.append(i)
 assert seen==list(range(g*256))
 assert [x for x in seen if x<n]==list(range(n))
 counts['lane']+=len(seen);counts['tails']+=len(seen)-n
# Exact disjoint half-open interval oracle, including systematic valid boundary cases.
for n in (0,1,255,256,257,N,N+1,U64):
 for ib in (0,4,4096,U64-3,U64):
  for ob in (0,4,4096,ib+8*n if ib+8*n<=U64 else U64,U64-3):
   for il,ol in ((min(U64,8*n),min(U64,4*n)),(max(0,min(U64,8*n)-1),min(U64,4*n)),(U64,U64)):
    a=buffers(n,ib,il,ob,ol);assert a==ref_buffers(n,ib,il,ob,ol)
    counts['buffers']+=1;counts['positive_buffers' if a else 'negative_buffers']+=1
for _ in range(10000):
 n=r.randrange(0,100000)
 ib=4*r.randrange(0,1<<60);ob=ib+8*n+4*r.randrange(0,50)
 il,ol=8*n,4*n
 mode=r.randrange(5)
 if mode==1:il=max(0,il-1)
 if mode==2:ob=ib
 if mode==3:ib+=1
 if mode==4:ib=U64-3
 a=buffers(n,ib,il,ob,ol);assert a==ref_buffers(n,ib,il,ob,ol)
 counts['buffers']+=1;counts['positive_buffers' if a else 'negative_buffers']+=1
assert grid(N+1)==0 and (N+1+255)//256+1==16777217
counts['wrong_grid']=1
assert (N+255)//256*256<N+256;counts['wrong_tail']=1
assert bits_index(2,1)!=2*255+1;counts['wrong_stride']=1
assert not buffers(1,U64-3,8,0,4);counts['wrong_overflow']=1
assert not buffers(1,0,8,4,4);counts['wrong_overlap']=1
assert not buffers(1,1,8,8,4);counts['wrong_alignment']=1
Path('oracle.json').write_text(json.dumps(counts,sort_keys=True,indent=1)+'\n')
print(json.dumps(counts,sort_keys=True))
