"""Capabilities probe on the same public GGUF URL; max 96 KiB accepted bodies."""
from email import policy
from email.parser import BytesParser
import json
import statistics
import time
from urllib.parse import urlsplit

from weights import ExactRanges, source

url,size=source("ud-iq2")
remote=ExactRanges(url,size)
checks=[]
try:
    loc=remote.get_location()
    assert len(remote(8192,8256))==64
    timings=[]
    for i in range(7):
        lo=16384+i*4096
        t=time.monotonic()
        assert len(remote(lo,lo+64))==64
        timings.append(time.monotonic()-t)
    for n in (2,8,20):
        spans=[(i*4096,i*4096+64) for i in range(n)]
        ranges="bytes="+",".join(f"{lo}-{hi-1}" for lo,hi in spans)
        result=dict(spans=n,requested_body_payload_bytes=n*64)
        with remote._worker().stream("GET",loc,headers={"Range":ranges,"Accept-Encoding":"identity"}) as response:
            content_type=response.headers.get("Content-Type","")
            result.update(status=response.status_code,http_version=response.http_version,
                          response_content_type=content_type.split(";",1)[0],
                          response_content_range=response.headers.get("Content-Range"))
            if response.status_code==206 and content_type.lower().startswith("multipart/byteranges;") and response.headers.get("Content-Encoding","identity")=="identity":
                body=bytearray()
                for piece in response.iter_raw():
                    if len(body)+len(piece)>32768:
                        raise ValueError("multipart exceeds bounded capability probe")
                    body.extend(piece)
                parts=list(BytesParser(policy=policy.default).parsebytes(
                    ("Content-Type: "+content_type+"\r\nMIME-Version: 1.0\r\n\r\n").encode()+body).iter_parts())
                expected={f"bytes {lo}-{hi-1}/{size}":remote(lo,hi) for lo,hi in spans}
                actual={p["Content-Range"]:p.get_payload(decode=True) for p in parts}
                result.update(parts=len(parts),body_size=len(body),byte_equal=len(parts)==n and actual==expected)
            else:
                result.update(byte_equal=False,body_size=0,note="Did not read body: not a valid multipart-206 response")
        checks.append(result)
        if not result["byte_equal"]:break
    print(json.dumps(dict(source=url,cdn_hostname=urlsplit(loc).hostname,method="GET only",checks=checks,
        warm_connection_single_range_64b_seconds=timings,
        warm_connection_single_range_median_seconds=statistics.median(timings)),indent=2))
finally:
    remote.close()
