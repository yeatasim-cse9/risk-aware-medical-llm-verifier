import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from r61_kaggle_preflight import quota_lines, quota_failure_class

class QuotaParsingTests(unittest.TestCase):
    def test_extracts_gpu_quota_lines(self):
        text="Resource  Quota  Used  Remaining\nGPU  30h  2h  28h\nCPU  30h  4h  26h"
        self.assertEqual(quota_lines(text),["Resource Quota Used Remaining","GPU 30h 2h 28h"])
    def test_ansi_and_spacing(self):
        self.assertEqual(quota_lines("\x1b[32mNvidiaTeslaT4 30h 3h 27h\x1b[0m"),["NvidiaTeslaT4 30h 3h 27h"])
    def test_secret_like_line_is_suppressed(self):
        self.assertEqual(quota_lines("GPU quota 30h\nAuthorization: Bearer abc123\n"),["GPU quota 30h"])
    def test_unrecognized_is_empty_or_quota(self):
        self.assertEqual(quota_lines("quota endpoint ok"),["quota endpoint ok"])
        self.assertEqual(quota_lines(""),[])
    def test_long_rows_are_bounded(self):
        self.assertEqual(len(quota_lines("GPU "+("x"*500))[0]),240)
    def test_failure_classification(self):
        self.assertEqual(quota_failure_class("Authentication required to call the Kaggle API"),"AUTH_OR_TOKEN_REJECTED")
        self.assertEqual(quota_failure_class("HTTP 401 Unauthorized"),"AUTH_OR_TOKEN_REJECTED")
        self.assertEqual(quota_failure_class("403 Forbidden"),"QUOTA_ENDPOINT_FORBIDDEN")
        self.assertEqual(quota_failure_class("timeout"),"API_TIMEOUT")
        self.assertEqual(quota_failure_class("unknown"),"UNCLASSIFIED_API_FAILURE")

if __name__=="__main__": unittest.main()
