#!/usr/bin/env python3
import hashlib, json, math, os, pathlib, platform, random, struct, subprocess, sys, tempfile, time
def f(x):return struct.unpack("<f",struct.pack("<f",x))[0]
def frame(mode,x,w,y):return struct.pack("<B4b5f",mode,*x,*w,y)
def reference(mode,x,w,y):
    x=[f(t/16) for t in x]
    p=f(f(f(f(w[0]*x[0])+f(w[1]*x[1]))+f(w[2]*x[2]))+f(w[3]*x[3]))
    if mode:
        e=f(p-y); w=[f(t-f(f(e*z)*0.0625)) for t,z in zip(w,x)]
    return struct.pack("<5f",p,*w)
def sha(b):return hashlib.sha256(b).hexdigest()
def run(binary,data,expected_rc=0):
    p=subprocess.run([str(binary)],input=data,capture_output=True,timeout=5)
    if p.returncode!=expected_rc:raise AssertionError((p.returncode,expected_rc,p.stderr[:300]))
    if p.stderr:raise AssertionError(p.stderr[:300])
    return p.stdout
def main():
    binary=pathlib.Path(sys.argv[1]).resolve()
    target=sys.argv[2]
    actual=(platform.system(),platform.machine())
    if (target=="macos" and actual!=("Darwin","arm64")) or (target=="linux" and actual!=("Linux","x86_64")):raise RuntimeError(actual)
    data=binary.read_bytes()
    if not (data[:4]==(b"\xcf\xfa\xed\xfe" if target=="macos" else b"\x7fELF")):raise RuntimeError("wrong executable format")
    rng=random.Random(20261230);digest=hashlib.sha256();counts=0;improved=0;start=time.monotonic()
    with tempfile.TemporaryDirectory() as d:
        checkpoint=pathlib.Path(d)/"weight.f32"
        for idx in range(32):
            x=[rng.randint(-16,16) for _ in range(4)];w=[rng.randint(-16,16)/16 for _ in range(4)];y=rng.randint(-16,16)/16
            q=frame(1,x,w,y)
            out=run(binary,q);assert out==reference(1,x,w,y)
            pred,*updated=struct.unpack("<5f",out)
            checkpoint.write_bytes(out[4:])
            saved=checkpoint.read_bytes();assert saved==out[4:]
            q2=frame(0,x,list(struct.unpack("<4f",saved)),y)
            reloaded=run(binary,q2);assert reloaded==reference(0,x,updated,y);assert reloaded[4:]==saved
            new_pred=struct.unpack("<f",reloaded[:4])[0]
            if abs(new_pred-y)<abs(pred-y):improved+=1
            assert abs(new_pred-y)<=abs(pred-y)+1e-7
            digest.update(q+out+q2+reloaded);counts+=2
    invalid=[b"",bytes(24),bytes(26),frame(2,[0]*4,[0]*4,0),frame(1,[17]*4,[0]*4,0),frame(1,[0]*4,[float("nan")]*4,0),frame(1,[0]*4,[0]*4,float("inf"))]
    for q in invalid:assert run(binary,q,2)==b""
    print(json.dumps({"target":target,"native_host":actual,"binary_sha256":sha(data),"dynamic_calls":counts,"training_steps":32,"reload_checks":32,"changed_loss_improved":improved,"invalid_no_output":len(invalid),"trace_sha256":digest.hexdigest(),"wall_seconds":time.monotonic()-start,"scope":"tiny synthetic f32 linear SGD/Q8-feature path, not 700M training, not Mac proof"},sort_keys=True))
if __name__=="__main__":main()
