"""Run the evaluator through an actual loopback HTTP server."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from english_chat_gate import check, criteria, DEFAULT_SEED

cases=criteria(DEFAULT_SEED)
model="test-model"
class Handler(BaseHTTPRequestHandler):
    count=0
    fail=False
    def reply(self,value):
        b=json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Length",str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        assert self.path=="/v1/models"
        self.reply({"data":[{"id":model}]})
    def do_POST(self):
        assert self.path=="/v1/chat/completions"
        body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        i=type(self).count
        type(self).count+=1
        history=body["messages"]
        if i==2:
            # Follow-up must carry the previous real answer, even a bad one.
            assert history[-2]["content"]!=cases[1][2] if self.fail else history[-2]["content"]==cases[1][2]
        expected=cases[i][2]
        if self.fail and i==1:
            expected="An irrelevant mention of "+expected
        self.reply({"choices":[{"message":{"content":expected}}]})
    def log_message(self,*args):
        pass
with ThreadingHTTPServer(("127.0.0.1",0),Handler) as server:
    thread=Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        url=f"http://127.0.0.1:{server.server_port}"
        good=check(url,model)
        Handler.count=0;Handler.fail=True
        bad=check(url,model)
        assert good["passed"] and good["correct"]==5
        assert not bad["passed"] and bad["correct"]==4
        print("Loopback passed 5/5 with valid replies and failed 4/5 on a distractor.")
    finally:
        server.shutdown()
        thread.join()
