"""Exact source/patch provenance and independent finite signature oracle, not an emitter run."""
import pathlib,hashlib,itertools,json,difflib,subprocess
p=pathlib.Path(__file__).resolve().parent
b=(p/'builtins-main.rt').read_bytes();f=(p/'builtins-feature-reference.rt').read_bytes();s=(p/'builtins-ex2.rt').read_bytes()
blob=lambda x:hashlib.sha1(b'blob '+str(len(x)).encode()+b'\0'+x).hexdigest()
assert blob(b)=='03a3863decdf8deeef1b4c3da3b43352fd9dd87a' and blob(f)=='0172adf528c591e5c0a41c8288b53f4c62d40ebf'
b,f,s=(x.decode() for x in (b,f,s))
added=[line[2:] for line in difflib.ndiff(b.splitlines(True),s.splitlines(True)) if line.startswith('+ ')];removed=[line[2:] for line in difflib.ndiff(b.splitlines(True),s.splitlines(True)) if line.startswith('- ')]
assert len(added)==8 and not removed
assert s.count('Ex2ApproxF32')==3 and s.count('ex2.approx.f32 {to}')==1
assert 'NativeF32' not in s and 'rattle_gpu_rsqrt_approx_f32' not in s
arm='''            (Builtin::Ex2ApproxF32, Some((to, Class::Float(Format::Binary32))))
                if given.len() == 1 && given[0] == Class::Float(Format::Binary32) =>
            {
                self.instruction(&format!("ex2.approx.f32 {to}, {}", values[0].text));
            }
'''
assert arm in s and arm in f and arm not in b
assert '"rattle_gpu_ex2_approx_f32" => Some(Builtin::Ex2ApproxF32),' in s and 'rattle_gpu_ex2_approx_f32' not in b
assert '_ => return Err(format!("it declares `{name}` with types other than its own")),' in s
# Independent finite type model of one new builtin. This tests intended signature,
# not MIR/actual emitter execution. Other builtin cases and unknown types not simulated.
classes=['f32','f64','u32','u64','ptr','none']; n=0; accepted=[]
for result in classes:
 for arity in range(4):
  for args in itertools.product(classes[:-1],repeat=arity):
   reference=(result,args)==('f32',('f32',))
   guard=result=='f32' and len(args)==1 and args[0]=='f32'
   assert reference==guard;n+=1
   if guard:accepted.append((result,args))
assert accepted==[('f32',('f32',))]
# Distinguish actual mutated source strings via exact source audit, not compile rejection.
for old,new in [('given.len() == 1 && given[0] == Class::Float(Format::Binary32)','given.len() == 2'),('Builtin::Ex2ApproxF32, Some((to, Class::Float(Format::Binary32)))','Builtin::Ex2ApproxF32, Some((to, Class::Int(IntTy::U32)))'),('ex2.approx.f32 {to}','ex2.approx.ftz.f32 {to}')]:
 mutated=s.replace(old,new,1);assert mutated!=s and arm not in mutated
print(json.dumps({'main_builtin_git_blob':'03a3863decdf8deeef1b4c3da3b43352fd9dd87a','feature_builtin_git_blob':'0172adf528c591e5c0a41c8288b53f4c62d40ebf','patched_git_blob':blob(s.encode()),'changed_lines_added':len(added),'changed_lines_removed':len(removed),'patch_sha256':hashlib.sha256((p/'ex2-f32.patch').read_bytes()).hexdigest(),'signature_cases':n,'accepted_signature_count':len(accepted),'source_mutation_controls':3,'scope':'Exact patch application and source/type model checks. No emitter build, PTX machine execution, IEEE/SFU/hardware proof, or upstream/main mutation.'},indent=2))
