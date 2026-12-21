import hashlib
import struct
import unittest
import test_v3_ordered_evidence as fixtures


class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.OrderTests()
        self.fixture.setUp()
        self.data = self.fixture.data
        self.audit = self.fixture.audit
        windows = []
        for idx in range(5):
            chunk = self.data["chunks"][str(idx)]
            raw = struct.pack("<100q", *chunk["expected_order_ns"])
            windows.append(dict(chunk=idx,order_sha256=hashlib.sha256(raw).hexdigest()))
            for row in chunk["rules"].values():
                row["growth_check"]=dict(PASS=True,n_kills=0,n_resets=0)
        self.data["manifest"]=dict(trace_schema=3,val_inputs=dict(windows=windows))
        self.row=self.fixture.row
        self.row.update(kills=1,growth_check=dict(PASS=True,n_kills=1,n_resets=1),
                        kill_events=[dict(step=20,timestamp_ns=19,portfolio_episode_id=0,
                                          resume_ns=20,chunk_id=0)])

    def test_complete(self):
        self.assertEqual(self.audit(),[])

    def test_wrong_source(self):
        self.data["manifest"]["val_inputs"]["windows"][2]["order_sha256"]="bad"
        self.assertIn("2:source",self.audit())

    def test_missing_resume(self):
        del self.row["kill_events"][0]["resume_ns"]
        self.assertTrue(self.audit())

    def test_rewind(self):
        self.row["kill_events"][0]["resume_ns"]=19
        self.assertTrue(self.audit())

    def test_unbalanced(self):
        self.row["growth_check"]["n_resets"]=2
        self.assertTrue(self.audit())

    def test_terminal_last(self):
        self.row["kill_events"][0].update(step=100,timestamp_ns=99,last_bar=True)
        del self.row["kill_events"][0]["resume_ns"]
        self.assertFalse(self.audit())

    def test_growth_failed(self):
        self.row["growth_check"]["PASS"]=False
        self.assertTrue(self.audit())


if __name__ == "__main__":
    unittest.main(defaultTest='SchemaTests')
