"""Gate regressions against a captured real smaller-model smoke report."""
from copy import deepcopy
import json
from pathlib import Path
from paired_chat_gate import verdict

report=json.loads((Path(__file__).resolve().parent.parent/'evidence'/'paired-local-smoke.json').read_text())
left=report['local']['trials']
right=report['candidate']['trials']
# This is a unit test of the comparator, never a target checkpoint run.
remote_receipt={'batches':3,'response_body_bytes':1440}
assert verdict(left,right,remote_receipt)['meets_full_qwen_target']
assert not verdict(left,right,remote_receipt,smoke=True)['meets_full_qwen_target']
assert not verdict(left,right,report['row_receipt'])['meets_full_qwen_target']

for key,bad in (('later_ids',31),('stream_token_sha256','wrong'),('stream_text_sha256','wrong'),
                ('prompt_sha256','different'),('complete_stream',False),('truncated',True)):
    edited=deepcopy(right)
    edited[0][key]=bad
    assert not verdict(left,edited,remote_receipt)['meets_full_qwen_target'], key

for key,bad in (('cache_n',1),('prompt_n',0),('prompt_n',300)):
    edited=deepcopy(right)
    edited[0]['server_timings'][key]=bad
    assert not verdict(left,edited,remote_receipt)['meets_full_qwen_target'], key

edited=deepcopy(right)
edited[0]['met_chat_target']=False
assert verdict(left,edited,remote_receipt)['same_greedy_output']
assert not verdict(left,edited,remote_receipt)['meets_full_qwen_target']
assert not verdict(left[:2],right[:2],remote_receipt)['meets_full_qwen_target']
print('Paired gate rejects missing transport, short/mismatched/unclean output, cached input, and slow candidate.')
