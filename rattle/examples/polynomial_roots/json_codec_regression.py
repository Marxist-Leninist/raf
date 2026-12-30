#!/usr/bin/env python3
# Copyright 2026 Rattle Foundation contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent bounded JSON/CLI regression for exact constant-polynomial inputs.
Runs a supplied native solver; Python JSON validates syntax/duplicate keys only.
This is not a formal proof of the complete codec or a polynomial-root theorem.
"""
import argparse, json, subprocess, hashlib
from pathlib import Path

class DuplicateKey(ValueError): pass
def strict_pairs(pairs):
    result={}
    for k,v in pairs:
        if k in result: raise DuplicateKey(k)
        result[k]=v
    return result
def reject_const(v): raise ValueError(v)
def strict_decode(raw):
    return json.loads(raw.decode('utf-8'),object_pairs_hook=strict_pairs,parse_constant=reject_const)

def run(exe,verb,raw):
    p=subprocess.run([exe,verb,'-'],input=raw,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=5)
    result=strict_decode(p.stdout)
    return p.returncode,result

def suite(exe):
    tests=[]
    # Legal insignificant whitespace, escaped property names, optional settings,
    # and nonzero exact constant coefficients in the documented input forms.
    for ws in ('',' ','\t','\r\n',' \n\t'):
        for key in ('coefficients',r'\u0063oefficients',r'coeff\u0069cients'):
            tests.append(('valid',f'{ws}{{"{key}"{ws}:{ws}[1]{ws}}}{ws}'.encode()))
    for coeff in ('1','-1','123456789012345678901234567890','"3/7"','"-3/7"','[1,2]','{"re":1,"im":2}','{"im":2,"re":1}'):
        tests.append(('valid',f'{{"coefficients":[{coeff}],"bits":4,"max_work":100}}'.encode()))
    # RFC-invalid encodings, truncations and leading zeros.
    base=b'{"coefficients":[1],"bits":4,"max_work":100}'
    for suffix in (b'null',b'false',b'0',b'{}',b'[]',b' ,',b'\x00',b'\x0c',b'//comment'):
        tests.append(('syntax_invalid',base+suffix))
    for raw in (b'',b'{',b'{"coefficients":',b'{"coefficients":[1,]}',b'{"coefficients":[1],}',b'{"coefficients":[01]}',b'{"coefficients":[-01]}',b'{"coefficients":[1],"bits":04}',b'{"coefficients":[1],"bits":+4}',b'{"coefficients":[1],"bits":4.}',b'{"coefficients":[1],"bits":4e}',b'{"coeffici\nents":[1]}',b'{"coefficients":["1\\x"]}',b'{"coefficients":["1\\u00G0"]}',b'{"coefficients":["1\x01"]}',b'{"coefficients":["1\xc0\x80"]}',b'{"coefficients":["1\xed\xa0\x80"]}',b'{"coefficients":["1\xf4\x90\x80\x80"]}',b'{"coefficients":[NaN]}',b'{"coefficients":[Infinity]}'):
        tests.append(('syntax_invalid',raw))
    # Duplicates must be detected after decoding the key's escape sequences.
    for key in (b'coefficients',br'\u0063oefficients',br'coeff\u0069cients'):
        tests.append(('syntax_invalid',b'{"coefficients":[1],"'+key+b'":[1]}'))
    for key in (b'bits',br'\u0062its',br'bi\u0074s'):
        tests.append(('syntax_invalid',b'{"coefficients":[1],"bits":4,"'+key+b'":4}'))
    for key in (b're',br'\u0072e'):
        tests.append(('syntax_invalid',b'{"coefficients":[{"re":1,"'+key+b'":1,"im":2}]}'))
    # Valid RFC grammar but invalid solver schema.
    for raw in (b'null',b'true',b'[]',b'{}',b'{"coefficients":1}',b'{"coefficients":[]}',b'{"coefficients":[1],"bit":4}',b'{"coefficients":[1],"bits":4,"unknown":0}',b'{"coefficients":[1],"bits":4.0}',b'{"coefficients":[1],"bits":false}',b'{"coefficients":[1],"bits":"4"}',b'{"coefficients":[[1,2,3]]}',b'{"coefficients":[{"re":1,"im":2,"extra":3}]}',b'{"coefficients":[{"re":1}]}',b'{"coefficients":[1.0]}',b'{"coefficients":["1/0"]}'):
        tests.append(('schema_invalid',raw))
    successes=0; counts={}
    for kind,raw in tests:
        valid=True
        try: strict_decode(raw)
        except (ValueError,UnicodeError): valid=False
        if kind=='syntax_invalid': assert not valid,('oracle unexpectedly valid',raw)
        else: assert valid,('oracle unexpectedly invalid',raw)
        rc,obj=run(exe,'solve',raw)
        if kind=='valid':
            assert rc==0 and obj['certificate']['roots']==[],(kind,raw,rc,obj)
            rc2,v=run(exe,'verify',json.dumps(obj,separators=(',',':')).encode())
            assert rc2==0 and v.get('verified') is True,(raw,rc2,v)
        else:
            assert rc==2 and obj.get('status')=='unsupported',(kind,raw,rc,obj)
        counts[kind]=counts.get(kind,0)+1; successes+=1
    return {'cases':successes,'counts':counts,'solver_sha256':hashlib.file_digest(Path(exe).open('rb'),'sha256').hexdigest(),'scope':'bounded CLI JSON/schema differential on constant nonzero polynomials; not full formal codec proof'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('executable');a=p.parse_args();print(json.dumps(suite(str(Path(a.executable).resolve())),sort_keys=True))

