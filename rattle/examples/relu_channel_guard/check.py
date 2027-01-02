"""Execute the native Rattle classifier on counts from checkpoint_probe.py."""
import subprocess
import json
import itertools
import pathlib
import sys
from collections import Counter
root=pathlib.Path(__file__).resolve().parent
exe=root/'target/prove/bin/inspect_channel'
def fn(*args):
    return int(subprocess.check_output([str(exe),*map(str,args)],text=True,timeout=5).strip())
def reference(a,b,p,m,d,invalid):
    if invalid or p>1: return 3
    if a or p: return 0
    if b or m or d: return 1
    return 2
for args in itertools.product((0,1,2,2**32-1),repeat=6):
    if fn(*args)!=reference(*args): raise RuntimeError(args)
print('Passed 4,096 boundary comparisons')
if len(sys.argv)<2: sys.exit(0)
path=pathlib.Path(sys.argv[1])
row=json.loads(path.read_text().splitlines()[0])
totals=Counter()
for code,n in row['counts'].items():
    if not (0<=int(code)<64 and type(n) is int and n>=0): raise ValueError('bad counts')
    fields=[(int(code)>>i)&1 for i in range(5,-1,-1)]
    totals[fn(*fields)]+=n
assert sum(totals.values())==24*4096
print(json.dumps({'steps':row['fp32_steps'],'other':totals[0],'silent_review':totals[1],
                  'isolated_trial_candidates':totals[2],'invalid':totals[3]}))
