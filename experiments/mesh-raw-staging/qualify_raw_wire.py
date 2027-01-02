
import numpy as np, math, hashlib, random, statistics, time, copy, itertools, json
from dataclasses import dataclass
@dataclass(frozen=True)
class Span:
    mode: str
    start: int
    end: int
    n: int
    scale: float

def plan(manifest, body_len, layout):
    if not isinstance(manifest,list) or len(manifest)!=len(layout):
        raise ValueError("manifest cardinality")
    spans={}
    cursor=0
    # strict contiguous canonical wire packing, independent of logical order.
    for m in manifest:
        name=m["name"]
        if type(name) is not str or name not in layout or name in spans:
            raise ValueError("unknown/duplicate name")
        shape=m["shape"]
        expected=layout[name]
        if not isinstance(shape,list) or any(type(d) is not int or d <= 0 for d in shape) or tuple(shape)!=expected:
            raise ValueError("shape")
        n=math.prod(expected)
        if n>268435456:
            raise ValueError("kernel bound")
        count=m.get("numel",n)
        if type(count) is not int or count!=n:
            raise ValueError("count")
        expected_mode="int4" if n>4096 and n%8==0 else "fp32"
        if m["mode"]!=expected_mode:
            raise ValueError("noncanonical encoding")
        size=n//2 if expected_mode=="int4" else 4*n
        a,b=m["offset"],m["nbytes"]
        if type(a) is not int or type(b) is not int or a!=cursor or b!=size or a<0 or b<=0 or a+b>body_len:
            raise ValueError("offset/length")
        if a%(16 if expected_mode=="int4" else 4):
            raise ValueError("misaligned raw view")
        sc=m["scale"]
        if type(sc) not in (int,float) or not math.isfinite(sc) or not 0<sc<=65504 or (expected_mode=="fp32" and sc!=1.):
            raise ValueError("scale")
        spans[name]=Span(expected_mode,a,a+b,n,float(sc))
        cursor+=b
    if spans.keys()!=layout.keys() or cursor!=body_len:
        raise ValueError("coverage")
    return tuple(spans.items())

def host_views(body, spans):
    whole=np.frombuffer(body,dtype=np.uint8)
    out={}
    for name,s in spans:
        v=whole[s.start:s.end]
        if s.mode=="fp32":
            v=v.view("<f4")
            if not np.isfinite(v).all():
                raise ValueError("nonfinite")
        out[name]=v
    return whole,out

def baseline(body, spans):
    # Mirrors original receive parse: per-tensor view then .copy().
    view=memoryview(body)
    out={}
    for name,s in spans:
        a=np.frombuffer(view[s.start:s.end],dtype=np.uint8 if s.mode=="int4" else "<f4")
        if s.mode=="fp32" and not np.isfinite(a).all():
            raise ValueError("nonfinite")
        out[name]=a.copy()
    return out

layout={}
shapes=[(1024,),(1024,),(1024,),(1024,),(64,128),(1024,1024),(1024,1024),(1024,1024),(1024,1024),(4096,1024),(4096,),(1024,4096),(1024,)]
names=["ln1.weight","ln1.bias","ln2.weight","ln2.bias","mha.U","mha.q.weight","mha.k.weight","mha.v.weight","mha.proj.weight","ff.0.weight","ff.0.bias","ff.2.weight","ff.2.bias"]
for block in range(8,20):
    for name,shape in zip(names,shapes):
        layout[f"tensor_{len(layout):03d}"]=shape
for name,shape in [("loop_embed",(6,256)),("mix_logit",(6,)),("gamma_logit",(6,)),("ln_rec.weight",(1024,)),("ln_rec.bias",(1024,)),("loop_cond_up.weight",(1024,256)),("loop_cond_up.bias",(1024,))]:
    layout[f"tensor_{len(layout):03d}"]=shape
assert len(layout)==163 and sum(math.prod(s) for s in layout.values())==151470604
def manifest_of(order):
    m=[];cur=0
    for name in order:
        shape=layout[name];n=math.prod(shape)
        mode="int4" if n>4096 and n%8==0 else "fp32"
        size=n//2 if mode=="int4" else 4*n
        m.append(dict(name=name,shape=list(shape),offset=cur,nbytes=size,mode=mode,scale=.125 if mode=="int4" else 1.0))
        cur+=size
    return m,cur
manifest,total=manifest_of(layout)
spans=plan(manifest,total,layout)
rng=np.random.default_rng(7723)
body=np.empty(total,dtype=np.uint8)
for name,s in spans:
    v=body[s.start:s.end]
    if s.mode=="int4":
        v[:]=rng.integers(0,256,len(v),dtype=np.uint8)
    else:
        v.view("<f4")[:]=rng.standard_normal(s.n,dtype=np.float32)
ref=baseline(body,spans)
whole,out=host_views(body,spans)
assert all(np.array_equal(ref[k].view(np.uint8),out[k].view(np.uint8)) for k in ref)
assert all(np.shares_memory(v,whole) and v.ctypes.data%4==0 for v in out.values())
assert sum(s.end-s.start for _,s in spans)==len(body)
int4=sum(s.mode=="int4" for _,s in spans)
print("synthetic schema",len(spans),int4,len(spans)-int4,"body bytes",total,"old H2D calls",int4+1,"raw H2D calls",1,"unchanged H2D bytes",total)
# Measure host packet decoding only, not GPU speed, pass each method same input and validations.
old=[];new=[]
for i in range(21):
    funcs=((baseline,old),(lambda b,s:host_views(b,s),new)) if i%2==0 else ((lambda b,s:host_views(b,s),new),(baseline,old))
    for fn,vs in funcs:
        t=time.perf_counter_ns();r=fn(body,spans);vs.append((time.perf_counter_ns()-t)/1e6);del r
print("host_decode_ms median",statistics.median(old),statistics.median(new))
# Admission negatives: changes only in candidate manifest, malformed data rejected. Misaligned raw packet falls back old path.
mutants=[]
def add(label,f):
    m=copy.deepcopy(manifest); f(m);mutants.append((label,m,total))
add("duplicate name",lambda m:m[1].update(name=m[0]["name"]))
add("unknown name",lambda m:m[0].update(name="bogus"))
add("shape mismatch",lambda m:m[0].update(shape=[1025]))
add("bool length",lambda m:m[0].update(nbytes=True))
add("gap",lambda m:m[1].update(offset=m[1]["offset"]+4))
add("overlap",lambda m:m[1].update(offset=m[1]["offset"]-4))
add("codec spoof",lambda m:m[5].update(mode="fp32"))
add("scale NaN",lambda m:m[5].update(scale=float("nan")))
add("scale enormous",lambda m:m[5].update(scale=65505))
add("element count wrong",lambda m:m[5].update(numel=7))
add("element count bool",lambda m:m[5].update(numel=True))
add("scale zero",lambda m:m[5].update(scale=0.))
add("scale negative",lambda m:m[5].update(scale=-.5))
add("size short",lambda m:m[5].update(nbytes=m[5]["nbytes"]-4))
add("size huge",lambda m:m[5].update(nbytes=2**80))
mutants += [("trailing byte",manifest,total+1),("truncated body",manifest,total-1)]
# Swap a 24-byte FP32 gate with a tensor first, making 16-byte INT4 pointer unaligned.
order=list(layout);order.remove("tensor_157");order.insert(0,"tensor_157")
m,n=manifest_of(order);mutants.append(("misaligned int4 offset",m,n))
for label,m,n in mutants:
    try: plan(m,n,layout)
    except (ValueError,KeyError,TypeError):pass
    else: raise AssertionError(label)
first=next(s for _,s in spans if s.mode=="fp32")
data=body[first.start:first.start+4].copy();body[first.start:first.start+4]=np.array([np.nan],dtype="<f4").view(np.uint8)
try: host_views(body,spans)
except ValueError: pass
else: raise AssertionError("nonfinite fp32")
body[first.start:first.start+4]=data
print("negative controls",len(mutants)+1)
# Random canonical order permutations: accept only safe 16B alignment; independently verify every accepted span.
rg=random.Random(90123);accepted=rejected=0
for i in range(500):
    order=list(layout);rg.shuffle(order);m,n=manifest_of(order)
    oracle=all(x["offset"]%(16 if x["mode"]=="int4" else 4)==0 for x in m)
    try: v=plan(m,n,layout)
    except ValueError:
        assert not oracle;rejected+=1
    else:
        assert oracle and len(v)==163;accepted+=1
print("permutations",accepted,rejected,"all outcomes match oracle")
print("PASS: bit exact, aliasing zero-copy, finite data and all controls; GPU not tested")
