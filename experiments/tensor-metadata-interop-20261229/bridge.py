"""Typed ctypes boundary. No arbitrary model-supplied authorization or CUDA launch."""
import ctypes as C, pathlib,threading
U=(1<<64)-1
def struct(name,fields):
 return type(name,(C.Structure,),{'_fields_':[(x,C.c_uint64) for x in fields.split()]})
Tensor=struct('Tensor','size version rows cols row_bytes col_bytes offset dtype device ordinal context allocation generation lease access')
Allocation=struct('Allocation','size version base capacity device ordinal context allocation generation lease access live')
Span=struct('Span','size version start end byte_span')
def make(cls,**kw):
 if set(kw)!={n for n,_ in cls._fields_ if n not in ('size','version')}:raise ValueError('exact fields')
 if any(type(v)!=int or not 0<=v<=U for v in kw.values()):raise ValueError('u64 field')
 return cls(size=C.sizeof(cls),version=1,**kw)
class Bridge:
 def __init__(self,path):
  self.lib=C.CDLL(str(pathlib.Path(path).resolve()))
  self.lib.raf_span.argtypes=[C.POINTER(Tensor),C.POINTER(Allocation),C.POINTER(Span)];self.lib.raf_span.restype=C.c_int
  self.lib.raf_gemm.argtypes=[C.POINTER(Tensor),C.POINTER(Allocation)]*3;self.lib.raf_gemm.restype=C.c_int
  self.lib.raf_abi_size.argtypes=[C.c_uint64];self.lib.raf_abi_size.restype=C.c_uint64
  self.lib.raf_abi_offset.argtypes=[C.c_uint64,C.c_uint64];self.lib.raf_abi_offset.restype=C.c_uint64
  for k,cls in enumerate((Tensor,Allocation,Span)):
   if self.lib.raf_abi_size(k)!=C.sizeof(cls):raise ValueError('ABI size')
   for i,(field,_) in enumerate(cls._fields_):
    if self.lib.raf_abi_offset(k,i)!=getattr(cls,field).offset:raise ValueError('ABI offset')
 def span(self,t,a):
  o=Span(C.sizeof(Span),1,0xfeed,0xbeef,0xcafe)
  rc=self.lib.raf_span(C.byref(t),C.byref(a),C.byref(o));return rc,o
 def gemm(self,*pairs):
  return self.lib.raf_gemm(*(C.byref(x) for pair in pairs for x in pair))
class LeaseBook:
 """Trusted single-process lifetime model. Actual allocator/driver must synchronize
 before release. No model caller may register allocations or create leases."""
 def __init__(self,bridge):
  self.bridge=bridge;self._lock=threading.RLock();self._records={};self._seen={};self._active=set();self._tokens={};self._next=0
 def register(self,record):
  with self._lock:
   k=record.allocation
   if not k or not record.generation or not record.lease or record.live!=1 or k in self._records or record.generation<=self._seen.get(k,0):raise ValueError('generation/identity')
   # Defensive copy; external changes cannot alter the trusted book.
   self._records[k]=Allocation.from_buffer_copy(record);self._seen[k]=record.generation
 def retire(self,k):
  with self._lock:
   if k in self._active:raise ValueError('in-flight')
   self._records.pop(k)
 def admit(self,a,b,c):
  with self._lock:
   a,b,c=(Tensor.from_buffer_copy(x) for x in (a,b,c))
   keys={a.allocation,b.allocation,c.allocation}
   if keys & self._active:return None
   try: pairs=[(x,self._records[x.allocation]) for x in (a,b,c)]
   except KeyError:return None
   if self.bridge.gemm(*pairs)!=0:return None
   # Exact snapshot is retained by trusted host; no numerical call in this example.
   self._active.update(keys);self._next+=1
   token=(self._next,frozenset(keys),tuple(bytes(x) for x in (a,b,c)))
   self._tokens[self._next]=token
   return token
 def complete(self,token,*,verified_device_sync=False):
  with self._lock:
   if verified_device_sync is not True or type(token) is not tuple or len(token)!=3 or self._tokens.get(token[0]) is not token:raise ValueError('synchronization/current token required')
   self._active.difference_update(token[1]);del self._tokens[token[0]]

