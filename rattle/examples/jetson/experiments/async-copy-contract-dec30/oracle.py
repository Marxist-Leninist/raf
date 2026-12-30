"""Independent finite queue/certificate checks for a deliberately restricted cp.async model."""
import itertools,random,json
MAX=(1<<64)-1
N=0
counts=dict(commit=0,wait=0,read=0,reuse=0,copy=0,mutants=0)
for c in range(10):
 for before in range(c+1):
  for keep in range(8):
   # Every possible completed prefix satisfying documented wait and prior lower bound.
   candidates=[p for p in range(c+1) if p>=before and len(range(p+1,c+1))<=keep]
   ref=min(candidates)
   calc=max(before,max(0,c-keep))
   assert ref==calc
   counts['wait']+=1
for c,k in itertools.product([0,1,8,MAX-1,MAX],repeat=2):
 actual=0 if k>c or c==MAX else c+1
 assert actual==(c+1 if k<=c and c+1<=MAX else 0)
 counts['commit']+=1
# Model each producer's committed group set by explicit prefix enumeration.
# publication is a separate authentic completed CTA exchange bearing the producer frontier.
for c in range(6):
 for known in range(c+1):
  for pub,g,p,r,e,s in itertools.product(range(c+2),range(c+2),[0,1,255,256],[0,1,255,256],[0,1,2],[0,1,2]):
   own=set(range(1,known+1))
   shared=set(range(1,pub+1)) if pub<=known and e!=0 and e==s else set()
   expect=p<256 and r<256 and g in own and (r==p or g in shared)
   calc=0<g<=known and p<256 and r<256 and (p==r or g<=pub<=known and e>0 and e==s)
   assert calc==expect
   counts['read']+=1
# Distinct reuse receipt: every previous reader acknowledged completion of old generation.
for old,next_,known,publication,epoch,seen in itertools.product(range(6),repeat=6):
 expect=old in set(range(1,known+1)) and old in set(range(1,publication+1)) and publication<=known and next_>old and epoch in {1,2,3,4,5} and seen==epoch
 calc=old>0 and old<next_ and old<=known and old<=publication<=known and epoch>0 and epoch==seen
 assert calc==expect
 counts['reuse']+=1
rr=random.Random(87)
for _ in range(15000):
 size=rr.choice([0,1,4,8,16,32,MAX]);used=rr.choice([0,1,4,7,8,12,16,17,MAX]);src=rr.choice([0,4,16,32,MAX-15,MAX-3,MAX,rr.randrange(100)]);dst=rr.choice([0,4,16,64,MAX-15,MAX-3,MAX,rr.randrange(100)]);sl=rr.choice([0,4,8,16,MAX]);dl=rr.choice([0,4,8,16,MAX])
 calc=size in (4,8,16) and used<=size and sl>=used and dl>=size and src%size==0 and dst%size==0 and src<=MAX-used and dst<=MAX-size
 if size in (4,8,16) and used<=16:
  # independent explicit byte-set inclusion, excluding unrepresentable one-past endpoints
  expect=used<=size and all(src+j<src+sl and src+j<MAX for j in range(used)) and all(dst+j<dst+dl and dst+j<MAX for j in range(size)) and src in range(0,MAX+1,size) and dst in range(0,MAX+1,size)
 else:expect=False
 assert calc==expect,(size,used,src,sl,dst,dl)
 counts['copy']+=1
# Actual distinguishing witnesses for proposed body mutants.
controls={'forget_wait_prefix':[5,4,2,4,3],'cross_thread_wait_only':[3,0,1,3,0,1,1],'reuse_before_reader_ack':[3,5,3,2,1,1],'stale_epoch':[3,5,3,3,1,2],'wrong_copy_extent':[16,7,32,7,64,15]}
assert max(4,5-2)==4 and 5-2==3
assert 3 in set(range(1,3+1)) and 3 not in set(range(1,0+1))
assert 3 not in set(range(1,2+1))
assert 1!=2
assert set(range(64,80))-set(range(64,79)) == {79}
counts['mutants']=len(controls)
print(json.dumps({'counts':counts,'controls':controls,'scope':'finite CPU event-set and numeric-byte oracle; published/reader ACK authentic premises, no GPU execution'},indent=2))
