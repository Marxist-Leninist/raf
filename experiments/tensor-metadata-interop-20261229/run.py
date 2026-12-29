import pathlib,json,subprocess,resource,os,time,sys
p=pathlib.Path(__file__).resolve().parent; kit=pathlib.Path(sys.argv[1]).resolve(); k=kit/'prove'; c=k/'prebuilt/library/core'; recipe=json.loads((k/'recipe.json').read_text())
def logic(linux=False):
 label='//bazel:checked_linux_logic' if linux else '//bazel:checked_logic'; a=next(z['args'] for z in recipe if z['mnemonic']=='RattleLogic' and z['label']==label); out=['--logic-hashes',str(k/('linux_logic.hashes' if linux else 'logic.hashes')),'--checked-logic',str(k/'prebuilt'/('checked_linux_logic' if linux else 'checked_logic'))];
 for i,x in enumerate(a):
  if x=='--logic':
   n,r=a[i+1].split('=',1); out+=['--logic',n+'='+str(k/'source'/r)]
 return out
base=['--threads','1','--crate-name','tensor_contracts','--library-crates','core']; core=['--interface',str(c/'core.rti'),'--contracts',str(c/'core.contracts')];
common=base+logic()
def run(name,args):
 argv=[str(kit/'rattle')]+args; (p/(name+'.argv.json')).write_text(json.dumps(argv)); t=time.monotonic()
 with (p/(name+'.log')).open('wb') as f:
  r=subprocess.run(['timeout','100s','nice','-n','19']+argv,cwd=p,stdout=f,stderr=subprocess.STDOUT,preexec_fn=lambda:resource.setrlimit(resource.RLIMIT_AS,(4<<30,4<<30)))
 print(name,r.returncode,round(time.monotonic()-t,3),'maxrss_kib',resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,flush=True);return r.returncode
if run('theorem',['theorem']+common+core+['--antt','Lib.antt='+str(p/'Lib.antt'),'--output',str(p/'main.theorem'),str(p/'main.rt')])!=0: raise SystemExit(1)
if run('typing',['typing']+common+['--output',str(p/'main.typing'),str(p/'main.theorem')])!=0:raise SystemExit(2)
if run('verdict',['verdict']+base+logic(True)+['--no-fallback','--output',str(p/'main.elf'),str(c/'core.theorem'),str(p/'main.theorem')])!=0:raise SystemExit(3)
