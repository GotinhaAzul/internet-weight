from types import SimpleNamespace
import unittest

from gemma_hybrid_layout import RangeStore
from summarize_trace import summarize


class TraceTest(unittest.TestCase):
    def test_exact_hits_and_repeated_downloads(self):
        events = [
            dict(event='route',layer=2,experts=[4]),
            dict(event='route',layer=2,experts=[4,6]),
            dict(event='ranges',layer=2,experts=[[4,[[0,4]]],[6,[[4,4]]]]),
        ]
        origin = SimpleNamespace(asset=SimpleNamespace(size=8), read=lambda o,n: bytes([o])*n)
        with RangeStore(origin,ram_budget=4) as store:
            store.trace=lambda event,**kw: events.append(dict(event=event,tier='web',**kw))
            for off in (0,4,0,0):
                self.assertEqual(store.read(off,4),bytes([off])*4)
            store.cache_only=True
            with self.assertRaisesRegex(ValueError,'refusing to predownload'):
                store.read(4,4)
            events.append(dict(event='done',origin_reads=store.stats['origin_reads'],origin_bytes=store.stats['origin_bytes']))
        out = summarize(events)
        self.assertEqual(out['reused_experts'],1)
        self.assertEqual(out['web_bytes_repeat_fetches'],4)
        self.assertEqual(out['web_ranges_downloaded_again'],1)
        self.assertEqual(out['cache_reads'],{'web/https':3,'web/ram':1})
        self.assertEqual(out['most_web_bytes'][0],{'layer':2,'expert':4,'web_bytes':8,'selections':2})
        self.assertEqual(out['web_bytes_without_unique_expert_attribution'],0)

    def test_missing_or_wrong_trailer_is_not_reported_as_complete(self):
        with self.assertRaisesRegex(ValueError,'incomplete'):
            summarize([])
        with self.assertRaisesRegex(ValueError,'counters disagree'):
            summarize([dict(event='done',origin_reads=1,origin_bytes=4)])
