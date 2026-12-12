"""Gate regressions against a captured real smaller-model smoke report."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from paired_chat_gate import supplied_rows, verdict

report=json.loads((Path(__file__).resolve().parent.parent/'evidence'/'paired-local-smoke.json').read_text())
left=report['local']['trials']
right=report['candidate']['trials']
# This is a unit test of the comparator, never a target checkpoint run.
with TemporaryDirectory() as handle:
    log=Path(handle)/'candidate.log'
    events=[dict(event='ple_batch',supplied_at_ns=t,data_bytes=b)
            for t,b in ((1,1440),(10,1440),(15,0),(29,1440),(35,0),(55,1440))]
    log.write_text('server startup\n'+'\n'.join(map(json.dumps,events))+'\n')
    windows=[(10,20),(30,40),(50,60)]
    partial=supplied_rows(log,windows)
    assert partial=={
        'batches':2,'response_body_bytes':2880,
        'per_prompt':[{'batches':1,'response_body_bytes':1440},
                      {'batches':0,'response_body_bytes':0},
                      {'batches':1,'response_body_bytes':1440}],
    }
    assert not verdict(left,right,partial)['meets_full_qwen_target']
    log.write_text(log.read_text()+json.dumps(dict(
        event='ple_batch',supplied_at_ns=33,data_bytes=1440))+'\n')
    remote_receipt=supplied_rows(log,windows)
    assert remote_receipt['batches']==3
    assert remote_receipt['response_body_bytes']==4320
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
