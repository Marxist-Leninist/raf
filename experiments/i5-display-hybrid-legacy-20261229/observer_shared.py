#!/usr/bin/env python3
"""User-session display observer; no raw input, no network, no sleep/restart."""
import argparse, collections, ctypes, hashlib, json, os, pathlib, subprocess, time
p=argparse.ArgumentParser()
p.add_argument("--seconds",type=int,default=30)
p.add_argument("--reassert",action="store_true",help="Only reassert existing 15 s DPMS policy after fresh idle check")
a=p.parse_args()
if not 1<=a.seconds<=600: raise SystemExit("bounded trial only")
if os.getuid()==0: raise SystemExit("run as local GUI user, never root")
env={"DISPLAY":":0","XAUTHORITY":str(pathlib.Path.home()/".Xauthority"),"PATH":"/usr/bin:/bin","LANG":"C"}
libpath=pathlib.Path(__file__).parent.resolve()/"libdisplay_eval.so"
if hashlib.sha256(libpath.read_bytes()).hexdigest()!="799ab54e9bf89ea637a58380898afb9f59fafbf9e92bd7851ae19966449023ff": raise SystemExit("model hash mismatch")
model=ctypes.CDLL(str(libpath)).display_eval
model.argtypes=[ctypes.c_uint64]*10; model.restype=ctypes.c_uint64
def cmd(*args):
 return subprocess.run(args,env=env,capture_output=True,text=True,timeout=2,check=True).stdout.strip()
def idle(): return int(cmd("/usr/bin/xprintidle"))
def on(): return "Monitor is On" in cmd("/usr/bin/xset","q")
def bucket(n):return min(3,n//2000) if n<8000 else (4 if n<15000 else 5)
hist=collections.deque(maxlen=8); counts={"samples":0,"model_recommend":0,"reasserted":0,"failures":0}
end=time.monotonic()+a.seconds
while time.monotonic()<end:
 try:
  n=idle(); display=on(); hist.append(bucket(n)); counts["samples"]+=1
  if len(hist)==8:
   result=model(*hist,int(display),1)
   if result not in (0,1):raise RuntimeError("invalid model result")
   counts["model_recommend"]+=int(result==1)
   # No model can lower the already-approved 15 s idle off threshold.
   # Re-read idle and current state immediately before fixed DPMS command.
   if a.reassert and result==1 and display and n>=15000 and idle()>=15000 and on():
    cmd("/usr/bin/xset","dpms","force","off");counts["reasserted"]+=1
 except (ValueError,RuntimeError,subprocess.SubprocessError,OSError):
  counts["failures"]+=1
  if counts["failures"]>=3:break
 time.sleep(2)
print(json.dumps(counts))
