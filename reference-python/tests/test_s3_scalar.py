import unittest
from evaluation3.longitudinal import row_result


class ScalarTests(unittest.TestCase):
    g=dict(id="q",kind="temporal",expected=[["c","1"]],answer=dict(type="number",value=8,unit="days"))

    def pred(self,value,cites=None):
        return dict(id="q",evidence=[["c","1"]],answer=dict(status="answer",value=value,
            citations=cites or [["c","1"]]))

    def test_bilingual_units(self):
        self.assertEqual(row_result(self.g,self.pred("٨ أيام"))["verdict"],"PASS")

    def test_negation_is_not_correct(self):
        self.assertNotEqual(row_result(self.g,self.pred("not 8 days"))["verdict"],"PASS")

    def test_partial_or_wrong_evidence(self):
        self.assertNotEqual(row_result(self.g,self.pred("8 days",[["other","2"]]))["verdict"],"PASS")

    def test_abstention(self):
        a=dict(id="q",answer=dict(status="abstain",value="",citations=[]))
        self.assertEqual(row_result(self.g,a)["diagnosis"],"false_abstain")
        g=dict(self.g,expected=[],answer=dict(type="unanswerable"))
        self.assertEqual(row_result(g,a)["verdict"],"PASS")

    def test_abstain_with_an_assertion_is_never_credited(self):
        g=dict(self.g,expected=[],answer=dict(type="unanswerable"))
        p=dict(id="q",answer=dict(status="abstain",value="",citations=[]),
               raw='{"status":"abstain","value":"8 days","citations":["E2"]}')
        r=row_result(g,p)
        self.assertEqual(r["verdict"],"REVIEW")
        self.assertEqual(r["reason"],"contradictory_abstention_payload")
