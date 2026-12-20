"""Small integration of the real layout planner, Pager and Linux sparse memfd."""
import os
import struct
import unittest
from concurrent.futures import ThreadPoolExecutor

from weights import plan
from run import checked_batch_cache, checked_graph_rows, route_ids
from run_sparse_qwen import Pager

class RowSize:
    def __call__(self, typ, d):
        assert typ == 0  # F32 stands in for file bytes in this tiny fixture.
        return d*4

class TestMemfdPaging(unittest.TestCase):
    def test_two_tensors_per_route_and_exact_refetch_after_eviction(self):
        lib=type("StubGGML",(),{"ggml_row_size":RowSize()})()
        header=b"h"*4096
        t=[]
        pos=4096
        for layer in range(28):
            for key in ("up","down"):
                t.append((f"blk.{layer}.ffn_{key}_exps.weight",(32,32,512,1),0,pos))
                pos+=4096*512
        size=len(header)+pos+4096
        routes,fixed=plan(lib,header,t,size)
        self.assertEqual(fixed, [(4096,8192), (size-4096,size)])
        self.assertEqual(len(routes),28)
        fd=os.memfd_create("iw-fixture")
        try:
            os.ftruncate(fd,size)
            def fetch(lo,hi):
                return bytes([1+(lo//4096)%254])*(hi-lo)
            with ThreadPoolExecutor(2) as pool:
                pager=Pager(fd,routes,pool,8192,fetch=fetch)
                for layer,expert in [(0,11),(0,11),(1,18),(0,11)]:
                    expected=0 if (layer,expert) in pager.cache else 1
                    self.assertEqual(pager.ensure(layer,[expert]),expected)
                    for lo,hi in pager.ranges((layer,expert)):
                        self.assertEqual(os.pread(fd,hi-lo,lo),fetch(lo,hi))
                    self.assertLessEqual(os.fstat(fd).st_blocks*512,8192)
                self.assertEqual((pager.hits,pager.misses),(1,3))
                with self.assertRaises(ValueError): pager.ensure(100,[0])
                with self.assertRaises(MemoryError): pager.ensure(0,[0,1])
        finally:
            os.close(fd)

    def test_exact_union_protocol(self):
        def msg(layer,rows,ids):
            bits=sum(1 << e for e in set(ids)).to_bytes(64,"little")
            return struct.pack("<II",layer,rows)+bits
        bank={3:[(0,3072,"up",0),(0,1024,"down",0)]}
        checked_batch_cache(bank,5,50*4096)
        with self.assertRaisesRegex(ValueError,"prefill batch needs"):
            checked_batch_cache(bank,5,50*4096-1)
        # Entirely coincident and entirely distinct per-row routes are both legal.
        for count in (10,23,50):
            self.assertEqual(route_ids(msg(3,5,range(count)),bank,5),(3,5,list(range(count))))
        for record in (b"", msg(4,1,range(10)), msg(3,1,range(11)), msg(3,2,range(9)),
                       msg(3,2,range(21)), msg(3,6,range(20)), msg(3,0,range(10))):
            with self.assertRaises(ValueError):
                route_ids(record,bank,5)

    def test_compares_every_batch_to_backend_counters(self):
        log="common_perf_print: prompt eval time = 25.00 ms / 5 tokens\ncommon_perf_print: eval time = 6.31 ms / 2 runs"
        self.assertEqual(checked_graph_rows(log,{3:[5,1,1],4:[5,1,1]}),(5,1,1))
        for bad in ({3:[1,1,1]}, {3:[5,2]}, {3:[5,1,1],4:[4,1,1,1]}):
            with self.assertRaises(ValueError):
                checked_graph_rows(log,bad)
        with self.assertRaisesRegex(ValueError,"missing"):
            checked_graph_rows(log.splitlines()[0],{3:[5,1,1]})

    def test_rejects_overlapping_tensors(self):
        lib=type("StubGGML",(),{"ggml_row_size":RowSize()})()
        t=[("a",(32,),0,0),("b",(32,),0,64)]
        with self.assertRaisesRegex(ValueError,"invalid GGUF layout"):
            plan(lib,b"h"*128,t,400)

if __name__=="__main__": unittest.main()
