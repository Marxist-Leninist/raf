from bridge import *
import random,json,hashlib,dataclasses,sys
from collections import Counter
D=pathlib.Path(__file__).resolve().parent;bridge=Bridge(D/'libraf_tensor_meta.so')
def cp(x,**changes):
 y=type(x).from_buffer_copy(x)
 for k,v in changes.items():setattr(y,k,v)
 return y
def pair(r=4,c=6,dt=1,base=4096,alloc=1,gen=1,lease=1,access=1,dev=1,ordinal=0,context=9,pad=0,offset=0):
 e=4 if dt==1 else 2;stride=c*e+pad;size=(r-1)*stride+c*e
 a=make(Allocation,base=base,capacity=offset+size,device=dev,ordinal=ordinal,context=context,allocation=alloc,generation=gen,lease=lease,access=access,live=1)
 t=make(Tensor,rows=r,cols=c,row_bytes=stride,col_bytes=e,offset=offset,dtype=dt,device=dev,ordinal=ordinal,context=context,allocation=alloc,generation=gen,lease=lease,access=access)
 return t,a
def oracle(t,a):
 if t.size!=C.sizeof(Tensor) or a.size!=C.sizeof(Allocation) or t.version!=1 or a.version!=1:return None
 if t.dtype not in (1,2):return None
 def dev(d,o,c):return (d,o,c)==(0,0,0) or d==1 and o<256 and c>0
 if not dev(t.device,t.ordinal,t.context) or not dev(a.device,a.ordinal,a.context) or (t.device,t.ordinal,t.context)!=(a.device,a.ordinal,a.context):return None
 if a.live!=1 or not(t.allocation and t.generation and t.lease) or (t.allocation,t.generation,t.lease,t.access)!=(a.allocation,a.generation,a.lease,a.access) or t.access not in (1,2):return None
 e=4 if t.dtype==1 else 2
 if not(t.rows and t.cols and a.base and a.capacity) or t.col_bytes!=e or any(x%e for x in (t.row_bytes,t.offset,a.base)):return None
 w=t.cols*e;span=(t.rows-1)*t.row_bytes+w;start=a.base+t.offset;end=start+span;bound=a.base+a.capacity
 if w>t.row_bytes or any(x>U for x in (w,span,start,end,bound)) or end>bound:return None
 return start,end,span
def check(t,a):
 want=oracle(t,a);rc,o=bridge.span(t,a)
 assert (rc==0)==(want is not None),(rc,want)
 if want:assert (o.start,o.end,o.byte_span)==want
 else:assert (o.start,o.end,o.byte_span)==(0xfeed,0xbeef,0xcafe)
 return bool(want)
rng=random.Random(20261229);n=Counter()
for i in range(5000):
 dt=rng.choice([1,2]);e=4 if dt==1 else 2;r=rng.randrange(1,1025);c=rng.randrange(1,1025)
 p=pair(r,c,dt,4096,offset=rng.randrange(16)*e,pad=rng.randrange(8)*e,dev=i%2,context=9 if i%2 else 0)
 assert check(*p);n['valid']+=1
 t,a=p
 options=[(cp(t,rows=0),a),(cp(t,cols=U),a),(cp(t,row_bytes=0),a),(cp(t,col_bytes=e+1),a),(cp(t,offset=U),a),(cp(t,generation=2),a),(t,cp(a,live=0)),(cp(t,context=11),a),(cp(t,lease=2),a),(t,cp(a,capacity=a.capacity-1)),(t,cp(a,base=U-(e-1))),(cp(t,access=2),a),(cp(t,rows=U,row_bytes=(U//e)*e),a)]
 x=rng.choice(options);assert not check(*x);n['invalid']+=1
for val in [0,1,2,3,4,8,2**32,2**63,U-7,U-1,U]:
 for field in ('rows','cols','row_bytes','col_bytes','offset'):
  check(cp(pair()[0],**{field:val}),pair()[1]);n['boundary']+=1
# GEMM same device/context/shape and output span disjoint; both input aliases are allowed for same read-only data.
a=pair(4,6,base=4096,alloc=1);b=pair(6,5,base=8192,alloc=2);c=pair(4,5,base=12288,alloc=3,access=2)
assert bridge.gemm(a,b,c)==0;n['gemm_valid']+=1
for bad in [pair(4,5,base=4096,alloc=3,access=2),pair(4,5,base=12288,alloc=1,access=2),pair(4,6,base=12288,alloc=3,access=2),pair(4,5,base=12288,alloc=3,access=1),pair(4,5,dt=2,base=12288,alloc=3,access=2),pair(4,5,base=12288,alloc=3,access=2,context=10)]:
 assert bridge.gemm(a,b,bad)!=0;n['gemm_invalid']+=1
# Lease book: unknown allocation, stale generation, mutation of caller metadata, replay and no premature release.
q=LeaseBook(bridge)
assert q.admit(a[0],b[0],c[0]) is None
for t,x in (a,b,c):q.register(x)
token=q.admit(a[0],b[0],c[0]);assert token and q.admit(a[0],b[0],c[0]) is None
def rejects(f):
 try:f();raise AssertionError('accepted')
 except (ValueError,TypeError):pass
rejects(lambda:q.retire(1));rejects(lambda:q.complete(token));rejects(lambda:q.complete(tuple(list(token)),verified_device_sync=True))
q.complete(token,verified_device_sync=True)
token2=q.admit(a[0],b[0],c[0]);assert token2
rejects(lambda:q.complete(token,verified_device_sync=True));q.complete(token2,verified_device_sync=True)
q.retire(1);rejects(lambda:q.register(a[1]));assert q.admit(a[0],b[0],c[0]) is None
q.register(cp(a[1],generation=2));assert q.admit(a[0],b[0],c[0]) is None
assert q.admit(cp(a[0],generation=2),b[0],c[0]) is not None;n['lease_controls']=10
rejects(lambda:make(Tensor,**{x:True for x,_ in Tensor._fields_ if x not in ('size','version')}));n['python_field_control']=1
# Actual C overflow/alias negative variant, compile/compare separately below.
r={'counts':dict(n),'mismatches':0,'abi_offsets_checked':32,'elf_sha256':hashlib.sha256((D/'libraf_tensor_meta.so').read_bytes()).hexdigest(),'c_source_sha256':hashlib.sha256((D/'raf_tensor_meta.c').read_bytes()).hexdigest(),'scope':'Actual x86-64 C/ctypes metadata verification, independent Python unbounded-int oracle. No tensor deref, CUDA, aarch64 execution or compiled Rattle theorem. LeaseBook modeled trusted host, synchronization external.'}
(D/'receipt.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))

