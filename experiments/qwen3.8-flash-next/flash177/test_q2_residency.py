"""Exercise the kernel page-cache counter against real Qwen header offsets."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import tempfile

from audit_q2_placement import CORE_SIZE, FETCH, fetch_prefix
from q2_residency import groups, inspect_file


def test(prefix, lib, directory):
    page=os.sysconf('SC_PAGE_SIZE')
    ranges=groups(prefix,lib,36,page)
    picks={'host_embedding':2,'host_experts':7,'cuda_intended_file_pages':3}
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path=Path(tmp)/'core-residency-fixture.gguf'
        with path.open('wb') as file:
            file.truncate(CORE_SIZE)
            file.write(prefix)
        try:
            inspect_file(path,lib,36)
        except ValueError as e:
            assert 'Sparse' in str(e)
        else:
            raise AssertionError('An incomplete sparse core must not look production ready')
        first=inspect_file(path,lib,36,fixture=True)
        with path.open('r+b') as f:
            for name,count in picks.items():
                used=set()
                for lo,hi in ranges[name]:
                    position=max(lo+2,(2*FETCH)//page+2)
                    if position>=hi-2 or position in used:
                        continue
                    assert os.pwrite(f.fileno(),b'x',position*page)==1
                    used.add(position)
                    if len(used)==count:
                        break
                    # Embedding region is one very large tensor, so add adjacent inner pages.
                    if name=='host_embedding':
                        for j in range(1,count):
                            assert os.pwrite(f.fileno(),b'x',(position+j)*page)==1
                            used.add(position+j)
                        break
                assert len(used)==count
        after=inspect_file(path,lib,36,fixture=True)
    delta={k:after['regions'][k]['resident_pages']-first['regions'][k]['resident_pages'] for k in picks}
    assert delta==picks,delta
    return {'scope':'Authentic Q2_0 header, fake sparse Linux file on tmpfs, real mincore. No actual tensor weights or GPU.',
            'added_resident_pages':delta,'non_sparse_gate_rejected_fixture':True,
            'before':first,'after':after}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--libggml-base',type=Path,required=True)
    p.add_argument('--work-dir',type=Path,required=True)
    p.add_argument('--prefix',type=Path,help='Previously downloaded 16 MiB pinned core prefix')
    a=p.parse_args()
    lib=C.CDLL(str(a.libggml_base.resolve(strict=True)))
    prefix=a.prefix.read_bytes() if a.prefix else fetch_prefix()
    # Keep the real descriptors and zero everything after the header. Do not
    # include even the first few real tensor pages in the test's sparse file.
    from layout import parse
    _,header,_=parse(prefix)
    prefix=prefix[:header].ljust(2*FETCH,b'\0')
    print(json.dumps(test(prefix,lib,a.work_dir),indent=2))
