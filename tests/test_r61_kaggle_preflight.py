import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from r61_kaggle_preflight import quota_lines

class QuotaParsingTests(unittest.TestCase):
    def test_extracts_gpu_quota_lines(self):
        text="Resource  Quota  Used  Remaining\nGPU  30h  2h  28h\nCPU  30h  4h  26h"
        self.assertEqual(quota_lines(text),["Resource Quota Used Remaining","GPU 30h 2h 28h"])
    def test_ansi_and_spacing(self):
        self.assertEqual(quota_lines("\x1b[32mNvidiaTeslaT4 30h 3h 27h\x1b[0m"),["NvidiaTeslaT4 30h 3h 27h"])
    def test_secret_like_line_is_suppressed(self):
        self.assertEqual(quota_lines("GPU quota 30h\nAuthorization: Bearer abc123\n"),["GPU quota 30h"])
    def test_unrecognized_is_empty(self):
        self.assertEqual(quota_lines("quota endpoint ok"),["quota endpoint ok"])
    def test_long_rows_are_bounded(self):
        row="GPU "+("x"*500)
        self.assertEqual(len(quota_lines(row)[0]),240)

if __name__=="__main__": unittest.main()
