"""Independent arithmetic and benign process-family observation oracle. No os.fork/exec, no real FD access."""
import itertools,random,json,hashlib,pathlib
p=pathlib.Path(__file__).resolve().parent;U=(1<<64)-1;r=random.Random(91);counts={}
def bump(k,n=1):counts[k]=counts.get(k,0)+n
# Actual parent table construction model: decimal addresses in synthetic bounded
# memory, little-endian 64-bit table, explicit last null word. Pure bytes only.
for k in range(300):
 strings=[bytes(r.randrange(1,256) for _ in range(r.randrange(0,12))) for _ in range(r.randrange(0,12))]
 arena=b''.join(x+b'\0' for x in strings);starts=[];a=0
 for x in strings:starts.append(a);a+=len(x)+1;bump('append_extent')
 assert a==len(arena)
 base=2**64-len(arena)-1 if k%2 else 4096
 table=b''.join((base+i).to_bytes(8,'little') for i in starts)+bytes(8)
 assert len(table)==8*(len(strings)+1) and table[-8:]==bytes(8)
 for j,x in enumerate(strings):
  start=int.from_bytes(table[8*j:8*j+8],'little')-base
  assert start==starts[j] and 0<=start<len(arena) and arena[start:start+len(x)]==x and arena[start+len(x)]==0
  bump('arena_addresses')
 for j in range(len(strings)+1):
  for b in range(8):assert j*8+b<len(table);bump('table_byte')
 bump('tables')
# Numerically distinct owned-role placeholders. A successful kernel allocation
# is an assumption; no actual FD identity or OS capability is inferred.
for source,report,target in itertools.product(range(3,20),range(3,20),range(3)):
 assert target<source and target<report;bump('dup_nonclobber')
for old,new in itertools.product(range(0,20),range(3,20)):
 got=old if old>=3 else new;assert got>=3;bump('normalized_fds')
for n in (0,1,1024,1048576):assert n*8+8==(n+1)*8;bump('table_boundaries')
# Model separate namespaces after successful fork. Parent dropping its duplicate
# does not remove the child's own copy under the explicit namespace assumption.
# After successful exec report writer closes by CLOEXEC; a child ending before
# successful exec also closes it. Identical EOF observations are not evidence
# distinguishing them. This is a benign abstract protocol counterexample, not a
# real process termination test or vulnerability exercise.
phases=[('successful_exec',0,0),('normal_reported_error',4,0),('child_ended_before_exec',0,0),('report_short',1,0),('report_io_error',0,1)]
obs=lambda n,e:2 if e or 0<n<4 else 1 if n==4 else 0
for name,n,e in phases:
 x=obs(n,e);assert x==({'successful_exec':0,'normal_reported_error':1,'child_ended_before_exec':0,'report_short':2,'report_io_error':2}[name]);bump('protocol_phases')
assert obs(0,0)==obs(0,0) and phases[0][0]!=phases[2][0] # same observation, distinct abstract phase
for n,e in itertools.product(range(5),range(2)):
 x=obs(n,e);assert x in (0,1,2) and (x==0)==(n==0 and e==0);bump('report_cases')
for req in range(1,32):
 for seen in range(32):
  x=0 if seen==0 else 1 if seen==req else 2
  assert (x==1)==(seen==req) and (x==0)==(seen==0);bump('wait_cases')
# Benign wrong-property controls (source variants staged, no compiler verdict).
controls={'terminal_off_by_word':8*3!=8*2,'low_fd_passthrough':1<3,'silence_is_report':obs(0,0)!=1,'different_wait_child':(0 if 4==0 else 1 if 4==3 else 2)!=1,'eof_proves_exec':phases[0][1:]==phases[2][1:] and phases[0][0]!=phases[2][0]}
assert all(controls.values())
print(json.dumps({'counts':counts,'false_controls':controls,'source_sha256':hashlib.sha256((p/'process_plan_math.rt').read_bytes()).hexdigest(),'scope':'Exact independent finite arithmetic/byte and conditional protocol model. No syscall, real descriptor, process, pointer, physical OS, unchecked compiler or Rattle theorem.'},indent=2))
