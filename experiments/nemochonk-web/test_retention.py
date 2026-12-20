"""Exercise real sparse writes, eviction and cold reset with small exact banks."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import unittest

from weights import M
from retention import NanoPager
from replay_retention import by_case, layer_bytes, replay


class TestRetention(unittest.TestCase):
    def test_causal_replay_matches_original_and_saves_bytes(self):
        ev=Path(__file__).parent/"evidence"/"ud-iq2-cpu-vm-batch5.events.jsonl"
        lay,by=by_case(ev)
        rr=by["single"]
        sizes=layer_bytes(lay,rr)
        lru=replay(rr,sizes,256*M,"lru",5)
        fair=replay(rr,sizes,256*M,"layer-retain",5)
        self.assertEqual([x["pager_bytes"] for x in lru], [1636564992,455147520,455147520])
        self.assertEqual([x["pager_bytes"] for x in fair], [1636564992,412434432,375422976])
        self.assertEqual([x["first_ever_expert_bytes"] for x in lru],
                         [x["first_ever_expert_bytes"] for x in fair])
        self.assertEqual([x["first_ever_expert_bytes"] for x in fair[1:]], [191004672,197787648])

    def test_both_policies_read_exact_bytes_and_clear_unaligned_banks(self):
        # Each bank begins 123 bytes into a page. Adjacent expert slots
        # consequently share pages and require a full-bank punch at reset.
        page=4096
        start=page+123
        size=start+2*512*page+page
        routes={0:[(start,page,"up",0)],1:[(start+512*page,page,"up",0)]}
        def fetch(lo,hi):
            return bytes(1+(a//page)%254 for a in range(lo,hi))
        fd=os.memfd_create("iw-retain-fixture")
        try:
            os.ftruncate(fd,size)
            end=start+2*512*page
            os.pwrite(fd,b"a"*start,0)
            os.pwrite(fd,b"b"*page,end)
            fixed=os.fstat(fd).st_blocks*512
            with ThreadPoolExecutor(2) as pool:
                for policy in ("lru","layer-retain"):
                    p=NanoPager(fd,routes,pool,3*page,fetch=fetch,policy=policy)
                    for layer,ids in ((0,[1,2]),(1,[3,4]),(0,[2,5]),(1,[4,5]),(0,[1,6])):
                        p.ensure(layer,ids)
                        self.assertLessEqual(p.used,3*page)
                        for expert in ids:
                            for lo,hi in p.ranges((layer,expert)):
                                self.assertEqual(os.pread(fd,hi-lo,lo), fetch(lo,hi))
                    self.assertGreater(os.fstat(fd).st_blocks*512,fixed)
                    p.release()
                    self.assertFalse(p.cache)
                    self.assertEqual(p.used,0)
                    self.assertEqual(os.fstat(fd).st_blocks*512,fixed)
                    self.assertEqual(os.pread(fd,start,0),b"a"*start)
                    self.assertEqual(os.pread(fd,page,end),b"b"*page)
        finally:
            os.close(fd)

if __name__=="__main__":
    unittest.main()
