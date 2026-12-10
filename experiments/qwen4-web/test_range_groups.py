"""Range transport integration: bytes skipped over by coalescing aren't populated."""
from concurrent.futures import ThreadPoolExecutor
import os
from range_groups import group_spans
from run_sparse_qwen import Pager

def main():
    spans=[(4096,8192),(12288,16384),(24576,1015808)]
    calls=[]
    def fetch(a,b):
        calls.append((a,b))
        return bytes(i%251 for i in range(a,b))
    with ThreadPoolExecutor() as pool:
        fd=os.memfd_create('test-range-groups')
        try:
            os.ftruncate(fd,1100000)
            os.pwrite(fd,b'K'*4096,8192)
            pager=Pager(fd,{0:[(0,4096)]},pool,1200000,fetch=fetch,gap=4096)
            groups=group_spans(spans,4096)
            assert len(groups)==2 and len(group_spans(spans,0))==3
            results=list(pool.map(pager.write_group,groups))
            assert sum(a for a,b in results)==sum(b-a for a,b in spans)
            assert sum(b for a,b in results)-sum(a for a,b in results)==4096
            assert os.pread(fd,4096,8192)==b'K'*4096
            for a,b in spans[:2]:
                assert os.pread(fd,b-a,a)==bytes(i%251 for i in range(a,b))
            assert len(calls)==2
        finally:
            os.close(fd)
    print('PASS: 3 exact spans in 2 requests; selected bytes match, gap untouched.')
if __name__=='__main__':main()
