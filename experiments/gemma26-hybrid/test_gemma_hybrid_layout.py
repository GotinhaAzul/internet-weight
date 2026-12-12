import concurrent.futures
import hashlib
import re
import struct
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

from gemma_hybrid_layout import Layout, Origin, RangeStore


def fixture(kind=2):
    def put(fmt,*args):
        return struct.pack("<"+fmt,*args)
    def string(s):
        b=s.encode()
        return put("Q",len(b))+b
    meta={"gemma4.block_count":1,"gemma4.expert_count":2,"gemma4.expert_used_count":1,
          "gemma4.expert_feed_forward_length":32,"gemma4.embedding_length":32}
    out=bytearray(b"GGUF"+put("IQQ",3,3,len(meta)+1))
    out+=string("general.architecture")+put("I",8)+string("gemma4")
    for k,v in meta.items():
        out+=string(k)+put("II",4,v)
    tensors=[
        ("blk.0.ffn_gate_inp.weight",(32,2),0,0),
        ("blk.0.ffn_gate_up_exps.weight",(32,64,2),kind,256),
        ("blk.0.ffn_down_exps.weight",(32,32,2),2,2816),
    ]
    for name,shape,q,off in tensors:
        out+=string(name)+put("I",len(shape))+put("Q"*len(shape),*shape)+put("IQ",q,off)
    out+=bytes(-len(out)%32)
    return bytes(out)+bytes(range(256))*16


class HybridTest(unittest.TestCase):
    def test_layout_exact_partition(self):
        raw=fixture()
        l=Layout.from_reader(lambda o,n:raw[o:o+n],len(raw))
        gate=l.experts[(0,"gate_up")]
        down=l.experts[(0,"down")]
        self.assertEqual(gate.expert_span(1),(l.data_offset+256+1152,1152))
        self.assertEqual(down.expert_span(1),(l.data_offset+2816+576,576))
        dense=sum(n for _,n in l.startup_spans())
        self.assertEqual(dense+gate.length+down.length,len(raw))
        with self.assertRaises(ValueError):
            down.expert_span(2)
        bad=fixture(kind=3)
        with self.assertRaisesRegex(ValueError,"Expected Q4_0"):
            Layout.from_reader(lambda o,n:bad[o:o+n],len(bad))
        with self.assertRaisesRegex(ValueError,"out-of-bounds"):
            Layout.from_reader(lambda o,n:raw[o:o+n],l.data_offset+2816+100)

    def test_http_range_persistence_corruption_and_budget(self):
        body=bytes(range(64))
        sent=[]
        mismatch=False
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                start,end=map(int,re.fullmatch(r"bytes=(\d+)-(\d+)",self.headers["Range"]).groups())
                sent.append((start,end))
                self.send_response(206)
                self.send_header("Content-Range",f"bytes {start+int(mismatch)}-{end}/{len(body)}")
                self.end_headers()
                self.wfile.write(body[start:end+1])

            def log_message(self,*args):
                pass
        srv=ThreadingHTTPServer(("127.0.0.1",0),Handler)
        thread=threading.Thread(target=srv.serve_forever,daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        model=SimpleNamespace(url=f"http://127.0.0.1:{srv.server_port}/model",
                              size=len(body),sha=hashlib.sha256(body).hexdigest())
        with self.assertRaises(ValueError):
            Origin(model)
        origin=Origin(model,allow_loopback=True)
        with tempfile.TemporaryDirectory() as d:
            with RangeStore(origin,d,disk_budget=16,ram_budget=8) as cache:
                self.assertEqual(cache.read(0,8),body[:8])
                self.assertEqual(cache.read(0,8),body[:8])
                self.assertEqual(cache.stats["ram_hits"],1)
                self.assertEqual(cache.read(8,8),body[8:16])
                self.assertEqual(cache.read(16,8),body[16:24])
                self.assertEqual(cache.stats["disk_evictions"],1)
                self.assertEqual(cache.stats["disk_bytes"],16)
                path=next(cache.root.glob("8-8-*.bin"))
            path.write_bytes(b"!"*8)
            with RangeStore(origin,d,disk_budget=16) as cache:
                self.assertEqual(cache.read(16,8),body[16:24])
                self.assertEqual(cache.stats["disk_hits"],1)
                self.assertEqual(cache.read(8,8),body[8:16])
                self.assertEqual(cache.stats["corrupt_blocks"],1)
                self.assertEqual(sent,[(0,7),(8,15),(16,23),(8,15)])
            with RangeStore(origin,trusted_hashes={(24,8):"0"*64}) as cache:
                with self.assertRaisesRegex(ValueError,"does not match"):
                    cache.read(24,8)
            mismatch=True
            with self.assertRaisesRegex(ValueError,"exact range"):
                origin.read(24,8)

    def test_singleflight(self):
        arrived=threading.Event()
        release=threading.Event()
        class Blocked:
            asset=SimpleNamespace(size=4)
            def read(self,o,n):
                arrived.set()
                if not release.wait(5):
                    raise TimeoutError()
                return b"data"
        with RangeStore(Blocked()) as cache, concurrent.futures.ThreadPoolExecutor() as pool:
            owner=pool.submit(cache.read,0,4)
            self.assertTrue(arrived.wait(2))
            follower=pool.submit(cache.read,0,4)
            for _ in range(200):
                if cache.stats["joined_reads"]:
                    break
                threading.Event().wait(.01)
            release.set()
            self.assertEqual(owner.result(2),b"data")
            self.assertEqual(follower.result(2),b"data")
            self.assertEqual(cache.stats["origin_reads"],1)
            self.assertEqual(cache.stats["joined_reads"],1)


if __name__=="__main__":
    unittest.main()
