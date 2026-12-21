import hashlib
import json
import unittest
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from contextlib import redirect_stdout
from io import StringIO

compare = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                             'scripts/validation/replay_check.py'))['compare']


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(t=1, action=0, action_mask=[1,0,0,0], obs_sha256='a'*64,
                        reward=0., pv=20., terminated=False, truncated=False,
                        chain_result='wait', chain_validated=0, closed_trades=[])
        self.data = dict(split='val', chunk=0, seed=1729, sequence=[0], s1_scores='s1',
                         manifest=dict(code_revision='a', runner_revision='b', runner_sha256='c'*64,
                                       config_sha256='d'*64, s1_scores_sha256='e'*64),
                         rows=[self.row])
        self.seal()

    def seal(self):
        raw = json.dumps(self.data['rows'], sort_keys=True, separators=(',',':'))
        self.data['trace_sha256'] = hashlib.sha256(raw.encode()).hexdigest()

    def result(self):
        with TemporaryDirectory() as d, redirect_stdout(StringIO()):
            paths = [Path(d)/n for n in ('a','b')]
            for p in paths:
                p.write_text(json.dumps(self.data))
            return compare(SimpleNamespace(capture_a=paths[0],capture_b=paths[1],out=None))

    def test_valid(self):
        self.assertEqual(self.result(),0)

    def test_truncated_without_terminal(self):
        self.data['sequence'].append(0)
        self.assertEqual(self.result(),1)

    def test_invalid_value(self):
        self.row['pv']=float('nan')
        self.seal()
        self.assertEqual(self.result(),1)

    def test_tampered(self):
        self.row['reward']=0.5
        self.assertEqual(self.result(),1)

    def test_missing_manifest(self):
        del self.data['manifest']
        self.assertEqual(self.result(),1)


if __name__ == '__main__':
    unittest.main()
