import unittest, random
from cuda_trace import check_trace,Reject
def ev(op,**kw):return dict(op=op,rc=0,thread=0,context=1,**kw)
def fixture():
    return [ev("create",device=0),ev("alloc",buffer=2,address=64,size=16),
            ev("stream_create",stream=3),ev("submit",stream=3,ranges=[[2,0,16]]),
            ev("sync",stream=3),ev("free",buffer=2),ev("stream_destroy",stream=3),
            ev("pop"),ev("destroy")]
class Test(unittest.TestCase):
    def test_clean(self):
        self.assertTrue(check_trace(fixture())["complete"])
        for i in range(1,9):
            self.assertEqual(check_trace(fixture()[:i])["status"],"open")
    def test_failures(self):
        for i in range(9):
            f=fixture();f[i]["rc"]=700
            self.assertEqual(check_trace(f),{"status":"driver_error_state_unknown",
                             "complete":False,"index":i,"rc":700})
    def test_controls(self):
        for cut in (0,1,2,4,5,6,7):
            f=fixture();f.pop(cut)
            with self.assertRaises(Reject):check_trace(f)
        changes=[(1,{"size":0}),(1,{"address":(1<<64)-1}),
                 (1,{"size":(1<<30)+1}),(1,{"buffer":True}),
                 (3,{"ranges":[[2,15,2]]}),(3,{"ranges":[[2,0,0]]}),
                 (3,{"ranges":[[9,0,1]]}),(3,{"thread":5}),
                 (3,{"stream":2}),(3,{"extra":0}),(4,{"rc":True})]
        for i,chg in changes:
            f=fixture();f[i].update(chg)
            with self.assertRaises(Reject):check_trace(f)
    def test_contexts(self):
        f=fixture()
        f.insert(3,ev("pop"));f.insert(4,dict(ev("push"),thread=1))
        for i in range(5,len(f)):f[i]["thread"]=1
        self.assertTrue(check_trace(f)["complete"])
        f=fixture();f.insert(1,dict(ev("push"),thread=1))
        with self.assertRaises(Reject):check_trace(f)
    def test_address_reuse(self):
        f=fixture()
        f.insert(6,ev("alloc",buffer=4,address=64,size=16))
        f.insert(7,ev("free",buffer=4))
        self.assertTrue(check_trace(f)["complete"])
        f[6]["buffer"]=2
        with self.assertRaises(Reject):check_trace(f)
    def test_streams(self):
        f=fixture();f.insert(3,ev("stream_create",stream=4))
        f.insert(5,ev("submit",stream=4,ranges=[[2,0,1]]))
        with self.assertRaises(Reject):check_trace(f)
        f.insert(7,ev("sync",stream=4));f.insert(9,ev("stream_destroy",stream=4))
        self.assertTrue(check_trace(f)["complete"])
    def test_cross_context(self):
        f=fixture()
        # Distinct contexts may reuse equal numeric addresses but not owned generations.
        f.insert(3,dict(ev("create",device=1),context=5))
        f.insert(4,dict(ev("alloc",buffer=6,address=64,size=16),context=5))
        f.insert(5,dict(ev("stream_create",stream=7),context=5))
        f.insert(6,dict(ev("submit",stream=7,ranges=[[6,0,16]]),context=5))
        f.insert(7,dict(ev("sync",stream=7),context=5))
        f.insert(8,dict(ev("stream_destroy",stream=7),context=5))
        f.insert(9,dict(ev("free",buffer=6),context=5))
        f.insert(10,dict(ev("pop"),context=5))
        f.insert(11,dict(ev("destroy"),context=5))
        self.assertTrue(check_trace(f)["complete"])
        for i,mutation in ((6,{"ranges":[[2,0,1]]}),(6,{"stream":3}),(9,{"buffer":2})):
            copy=[dict(e) for e in f];copy[i].update(mutation)
            with self.assertRaises(Reject):check_trace(copy)
    def test_random_ranges(self):
        r=random.Random(9602)
        for _ in range(2000):
            size=r.randrange(1,4097);off=r.randrange(0,size+2);n=r.randrange(0,size+2)
            f=fixture();f[1]["size"]=size;f[3]["ranges"]=[[2,off,n]]
            expected= n>0 and set(range(off,off+n)).issubset(range(size))
            if expected:self.assertTrue(check_trace(f)["complete"])
            else:
                with self.assertRaises(Reject):check_trace(f)
if __name__=="__main__":unittest.main()
