"""Reuse the public shard redirect and HTTP/2 connection for pinned exact ranges."""
import threading,time
from urllib.parse import urlsplit
import httpx
from layout import URL,SIZE

class ExactRanges:
    def __init__(self,url=URL,size=SIZE):
        self.url=url; self.size=size
        self.lock=threading.Lock()
        self.local=threading.local()
        self.clients=[]
        self._loc=None
        self.bootstrap=self._new_client()
    def _new_client(self):
        client=httpx.Client(http2=True,follow_redirects=False,
            limits=httpx.Limits(max_connections=1,max_keepalive_connections=1),
            timeout=httpx.Timeout(50,connect=12))
        self.clients.append(client)
        return client
    def _worker(self):
        if not hasattr(self.local,"client"):
            with self.lock:
                self.local.client=self._new_client()
        return self.local.client
    def get_location(self):
        with self.lock:
            if self._loc is None:
                r=self.bootstrap.get(self.url+"?iw_public_range_session=2",
                    headers={"Range":"bytes=0-31","Accept-Encoding":"identity"})
                if r.status_code not in (301,302,303,307,308):
                    raise RuntimeError(f"pinned shard did not redirect: {r.status_code}")
                loc=r.headers.get("Location","")
                u=urlsplit(loc)
                if u.scheme!="https" or not u.hostname or not (u.hostname.endswith(".cdn.hf.co") or u.hostname.endswith(".hf.co")):
                    raise ValueError("unexpected pinned shard redirect destination")
                self._loc=loc
            return self._loc
    def __call__(self,a,b):
        if not (0<=a<b<=self.size):raise ValueError("out of range")
        for attempt in range(5):
            loc=None
            try:
                loc=self.get_location()
                with self._worker().stream("GET",loc,headers={"Range":f"bytes={a}-{b-1}","Accept-Encoding":"identity"}) as r:
                    if r.status_code==206:
                        if r.headers.get("Content-Range")!=f"bytes {a}-{b-1}/{self.size}" or r.headers.get("Content-Encoding","identity")!="identity":
                            raise ValueError("wrong range or encoding from CDN")
                        data=bytearray()
                        for part in r.iter_raw():
                            if len(data)+len(part)>b-a:
                                raise ValueError("oversized range from CDN")
                            data.extend(part)
                        if len(data)!=b-a:
                            raise ValueError("short range from CDN")
                        return data
                    if r.status_code in (401,403):
                        with self.lock:
                            if self._loc==loc:self._loc=None
                    elif r.status_code not in (408,429,500,502,503,504):
                        raise ValueError(f"unexpected CDN status {r.status_code}")
            except httpx.RequestError:
                pass
            time.sleep(attempt+1)
        raise IOError("could not retrieve exact pinned range after retries")
    def close(self):
        for client in self.clients:
            client.close()
