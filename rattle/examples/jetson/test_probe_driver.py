import ctypes as C
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from io import StringIO
import json
from probe_driver import inspect_driver, main

class Fn:
    def __init__(self, f):
        self.f=f
    def __call__(self,*args):
        return self.f(*args)

class Fake:
    def __init__(self, cc=(8,7), count=1, error=None, version=13020):
        self.calls=[]
        def make(name, fn):
            def wrapped(*args):
                self.calls.append(name)
                return 123 if error==name else fn(*args)
            setattr(self,name,Fn(wrapped))
        def put(p, v):
            C.cast(p,C.POINTER(C.c_int))[0]=v
            return 0
        make("cuInit", lambda flags: 0)
        make("cuDriverGetVersion", lambda p: put(p,version))
        make("cuDeviceGetCount", lambda p: put(p,count))
        make("cuDeviceGet", lambda p,i: put(p,i+10))
        def attr(p,a,d):
            if d<10 or a not in (75,76):
                return 1
            return put(p,cc[a-75])
        make("cuDeviceGetAttribute", attr)
        def name(p,n,d):
            if n!=256 or d<10:
                return 1
            C.memmove(p,b"Orin fixture\0",13)
            return 0
        make("cuDeviceGetName",name)

class Test(unittest.TestCase):
    def test_orin(self):
        f=Fake()
        r=inspect_driver(f)
        self.assertEqual(r["compute_capability"],[8,7])
        self.assertEqual(r["driver_api_version"],13020)
        self.assertTrue(r["matches_sm87"])
        self.assertFalse(r["device_kernel_test"])
        self.assertEqual(len(f.calls),7)
    def test_wrong_target(self):
        for cc in ((7,5),(8,6),(8,9),(9,0)):
            self.assertFalse(inspect_driver(Fake(cc))["matches_sm87"])
    def test_ordinals(self):
        for n in (-1,True,1<<31,1.0):
            f=Fake()
            with self.assertRaises(ValueError):
                inspect_driver(f,n)
            self.assertEqual(f.calls,[])
        for n in (0,1):
            self.assertEqual(inspect_driver(Fake(count=2),n)["ordinal"],n)
        for n,c in ((0,0),(1,1),(0,-1)):
            with self.assertRaises(ValueError):
                inspect_driver(Fake(count=c),n)
    def test_driver_errors(self):
        for name in ("cuInit","cuDriverGetVersion","cuDeviceGetCount",
                     "cuDeviceGet","cuDeviceGetAttribute","cuDeviceGetName"):
            with self.assertRaisesRegex(RuntimeError,name):
                inspect_driver(Fake(error=name))
    def test_invalid_reply(self):
        for f in (Fake(cc=(0,7)),Fake(cc=(8,-1)),Fake(version=0)):
            with self.assertRaises(ValueError):
                inspect_driver(f)
    def test_cli(self):
        for expected, driver in ((0,Fake()),(2,Fake((8,6))),(1,Fake(error="cuInit"))):
            out=StringIO()
            with patch("probe_driver.C.CDLL",return_value=driver), redirect_stdout(out):
                self.assertEqual(main([]),expected)
            self.assertFalse(json.loads(out.getvalue())["device_kernel_test"])
        out=StringIO()
        with patch("probe_driver.C.CDLL",side_effect=OSError("no driver")), redirect_stdout(out):
            self.assertEqual(main([]),1)
        self.assertIn("driver_probe_error",json.loads(out.getvalue()))
    def test_missing_symbol(self):
        f=Fake()
        del f.cuDeviceGetAttribute
        with self.assertRaises(AttributeError):
            inspect_driver(f)
if __name__=="__main__":
    unittest.main()
