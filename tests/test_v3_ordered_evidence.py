"""Offline regression tests for persisted VAL v3 evidence."""
import unittest
from pathlib import Path
import importlib.util
import json

path = Path(__file__).resolve().parents[1]/'scripts/validation/v3_report.py'
spec = importlib.util.spec_from_file_location('v3_report', path)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


class OrderTests(unittest.TestCase):
    def setUp(self):
        self.data = {'completed_chunks': list(range(5)), 'chunks': {}}
        for i in range(5):
            times = list(range(i*100, (i+1)*100))
            self.data['chunks'][str(i)] = {
                'chunk': i, 'expected_order_ns': times,
                'coverage': dict(chunk=i, start_ts=times[0], end_ts=times[-1], expected_bars=100),
                'rules': {name: dict(unique_bars=100, steps_including_replays=100,
                                     visit_order_ns=times.copy(), kills=0, kill_events=[],
                                     timestamp_visit_counts=dict.fromkeys(times, 1))
                          for name in report.RULES}}
        self.row = self.data['chunks']['0']['rules'][report.RULES[0]]

    def audit(self):
        return report.ordered_evidence(json.loads(json.dumps(self.data, sort_keys=True)))

    def test_sorting(self):
        self.assertEqual(self.audit(), [])

    def test_reverse(self):
        self.row['visit_order_ns'].reverse()
        self.assertTrue(self.audit())

    def test_replay(self):
        self.row['visit_order_ns'][8] = 7
        self.assertTrue(self.audit())

    def test_low_individual_coverage(self):
        for n in (99,98):
            self.row.update(unique_bars=n, steps_including_replays=n,
                            visit_order_ns=list(range(n)), timestamp_visit_counts=dict.fromkeys(range(n),1))
            self.assertEqual(bool(self.audit()), n < 99)

    def test_legacy(self):
        del self.row['visit_order_ns']
        self.assertTrue(self.audit())

    def test_kill(self):
        self.row.update(kills=1, kill_events=[dict(step=20,timestamp_ns=19,portfolio_episode_id=0)])
        self.assertFalse(self.audit())
        self.row['kill_events'][0]['step']=21
        self.assertTrue(self.audit())

    def test_wrong_chunk(self):
        self.data['chunks']['2']['chunk']=1
        self.assertTrue(self.audit())

    def test_missing_id(self):
        self.data['completed_chunks'].pop()
        self.assertTrue(self.audit())


if __name__ == '__main__':
    unittest.main()

