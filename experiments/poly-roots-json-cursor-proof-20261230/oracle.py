from itertools import product
import json
from pathlib import Path
WS=b' \t\r\n';MAX=(1<<64)-1
def actual(bs,i,lit):
 peek=bs[i] if i<len(bs) else None
 bump=(peek,i if peek is None else i+1)
 j=i
 if i<=len(bs):
  while j<len(bs) and bs[j] in WS:j+=1
 if i+len(lit)>MAX or i+len(lit)>len(bs):match=False;end=i
 else:
  match=bs[i:i+len(lit)]==lit;end=i+len(lit) if match else i
 return peek,bump,j,(match,end)
def expected(bs,i,lit):
 suffix=bs[i:] if i<len(bs) else b''
 peek=next(iter(suffix),None)
 end=i+len(lit)
 ok=end<=len(bs) and suffix.startswith(lit)
 ws=len(suffix)-len(suffix.lstrip(WS))
 return peek,(peek,i+int(peek is not None)),i+ws,(ok,end if ok else i)
alphabet=(0,9,10,13,32,65,116)
counts={'comparisons':0,'literal_accept':0,'literal_reject':0,'bad_advance':0,'bad_match':0,'bad_bump':0,'bad_skip':0}
for n in range(5):
 for t in product(alphabet,repeat=n):
  bs=bytes(t)
  for i in (*range(n+2),MAX-1,MAX):
   for lit in (b'',b't',b'true',b'false',b'null',b'A',b'\x00',b'\tA',bytes(t[:2])):
    a=actual(bs,i,lit);b=expected(bs,i,lit);assert a==b
    counts['comparisons']+=1;counts['literal_accept' if a[3][0] else 'literal_reject']+=1
    if a[3][0] and i+1!=a[3][1]:counts['bad_advance']+=1
    if i+len(lit)<=len(bs) and not a[3][0]:counts['bad_match']+=1
    if a[0] is not None and a[1][1]!=i:counts['bad_bump']+=1
    if a[2]!=i:counts['bad_skip']+=1
assert all(counts[k]>0 for k in ('bad_advance','bad_match','bad_bump','bad_skip'))
Path(__file__).with_name('oracle.json').write_text(json.dumps(counts,sort_keys=True,indent=1)+'\n')
print(json.dumps(counts,sort_keys=True))
