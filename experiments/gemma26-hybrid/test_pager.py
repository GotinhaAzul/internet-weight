import os
import socket
import tempfile
import threading
import unittest
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor

from pager import PACKET, PAGE, Pager, punch, stage_fixed

@dataclass
class Matrix:
    offset: int
    def expert_span(self,e):
        if not 0<=e<4:
            raise ValueError('expert out of range')
        return self.offset+e*PAGE,PAGE

class TestPager(unittest.TestCase):
    def test_sync_and_overlap_publish_same_bytes_without_touching_original(self):
        pattern=b'G'*PAGE+b'U'*PAGE+b'0'*PAGE+b'1'*PAGE+b'2'*PAGE+b'3'*PAGE+b'4'*PAGE+b'5'*PAGE+b'6'*PAGE+b'7'*PAGE+b'T'*PAGE
        experts={(0,'gate_up'):Matrix(2*PAGE),(0,'down'):Matrix(6*PAGE)}
        mask=bytes([0b0101])+bytes(63)
        start_down=threading.Event()
        finish_down=threading.Event()
        def read(offset,n):
            if 6*PAGE<=offset<10*PAGE:
                start_down.set()
                if not finish_down.wait(3):
                    raise TimeoutError('test waiter')
            return pattern[offset:offset+n]

        seen=[]
        for mode in ('sync','overlap'):
            start_down.clear();finish_down.clear()
            with tempfile.TemporaryFile() as model:
                fd=model.fileno()
                os.ftruncate(fd,len(pattern))
                try:
                    punch(fd,0,PAGE)
                except OSError:
                    self.skipTest('staging test filesystem does not support punching')
                with ThreadPoolExecutor(max_workers=2) as pool:
                    stage_fixed(fd,[(0,2*PAGE),(10*PAGE,PAGE)],read,pool)
                events=[]
                pager=Pager(fd,experts,read,mode,trace=lambda event,**fields: events.append(dict(event=event,**fields)))
                first,second=socket.socketpair()
                with first,second,ThreadPoolExecutor(1) as worker:
                    second.settimeout(4)
                    def run():
                        try:
                            return pager.serve(first)
                        finally:
                            first.close()
                    task=worker.submit(run)
                    def send(op,k):
                        second.sendall(PACKET.pack(op,k,0,1,mask))
                    def use(k):
                        send(b'N',k)
                        self.assertEqual(second.recv(1),b'Y')
                        t=experts[0,'gate_up' if k==b'U' else 'down']
                        result=b''.join(os.pread(fd,n,o) for o,n in (t.expert_span(e) for e in (0,2)))
                        send(b'D',k)
                        return result
                    send(b'R',b'-')
                    got_up=use(b'U')
                    self.assertEqual(start_down.wait(.1),mode=='overlap')
                    finish_down.set()
                    got_down=use(b'D')
                    second.shutdown(socket.SHUT_WR)
                    task.result(timeout=5)
                self.assertEqual(pager.stats['route_events'],1)
                self.assertEqual(pager.stats['expert_ops'],2)
                self.assertEqual(events[0],dict(event='route',route=1,layer=0,batch_tokens=1,experts=(0,2)))
                self.assertEqual({e['kind'] for e in events if e['event']=='ranges'},{'U','D'})
                self.assertEqual(sum(e['elapsed_ns'] for e in events if e['event']=='wait'),pager.stats['expert_wait_ns'])
                self.assertEqual(os.pread(fd,2*PAGE,0),pattern[:2*PAGE])
                self.assertEqual(os.pread(fd,PAGE,10*PAGE),b'T'*PAGE)
                self.assertEqual(os.pread(fd,8*PAGE,2*PAGE),bytes(8*PAGE))
                seen.append(got_up+got_down)
        self.assertEqual(seen,[b'0'*PAGE+b'2'*PAGE+b'4'*PAGE+b'6'*PAGE]*2)

    def test_missing_route_never_gets_ack(self):
        with tempfile.TemporaryFile() as model:
            p=Pager(model.fileno(),{},lambda *_:self.fail('read before route'),'overlap')
            first,second=socket.socketpair()
            with first,second:
                second.sendall(PACKET.pack(b'N',b'U',0,1,bytes([1])+bytes(63)))
                with self.assertRaisesRegex(ValueError,'matching route'):
                    p.serve(first)

    def test_origin_failure_never_publishes_ready_ack(self):
        with tempfile.TemporaryFile() as model:
            def read(*_):
                raise OSError('origin unavailable')
            p=Pager(model.fileno(),{(0,'gate_up'):Matrix(0),(0,'down'):Matrix(4*PAGE)},read,'sync')
            first,second=socket.socketpair()
            with first,second:
                second.sendall(PACKET.pack(b'R',b'-',0,1,bytes([1])+bytes(63)))
                second.sendall(PACKET.pack(b'N',b'U',0,1,bytes([1])+bytes(63)))
                with self.assertRaisesRegex(OSError,'origin unavailable'):
                    p.serve(first)
                first.close()
                self.assertEqual(second.recv(1),b'')

if __name__=='__main__':
    unittest.main()
