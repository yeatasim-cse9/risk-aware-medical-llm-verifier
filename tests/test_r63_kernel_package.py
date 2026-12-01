import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL_DIR = ROOT / "kernels" / "r63"

class R63KernelPackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads((KERNEL_DIR / "R63_Qwen_Pilot.ipynb").read_text(encoding="utf-8"))
        cls.metadata = json.loads((KERNEL_DIR / "kernel-metadata.json").read_text(encoding="utf-8"))
        cls.code = "".join(
            "".join(cell.get("source", []))
            for cell in cls.notebook["cells"]
            if cell.get("cell_type") == "code"
        )

    def test_notebook_json_and_code_compile(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        compile(self.code, "R63_Qwen_Pilot.ipynb", "exec")

    def test_saved_kernel_is_private_and_gpu_disabled(self):
        self.assertTrue(self.metadata["is_private"])
        self.assertFalse(self.metadata["enable_gpu"])
        self.assertTrue(self.metadata["enable_internet"])
        self.assertNotIn("machine_shape", self.metadata)

    def test_only_verified_private_dataset_is_attached(self):
        self.assertEqual(
            self.metadata["dataset_sources"],
            ["yeatasimbillah/r61-qwen-pilot-inputs"],
        )
        self.assertEqual(self.metadata["competition_sources"], [])
        self.assertEqual(self.metadata["kernel_sources"], [])
        self.assertEqual(self.metadata["model_sources"], [])

    def test_notebook_defaults_to_no_gpu_authorization(self):
        self.assertIn('R61_GPU_AUTHORIZED = "NO"', self.code)

    def test_runner_commit_and_git_blob_are_pinned(self):
        self.assertIn('RUNNER_COMMIT = "e926e2eaf591c46bb7d8257cdea06baa3b3e8020"', self.code)
        self.assertIn('RUNNER_GIT_BLOB_SHA1 = "55dd00bcc64acc93be617c49e93d9bd6ca76bc53"', self.code)

    def test_notebook_captures_wall_clock_before_dependency_install(self):
        self.assertLess(
            self.code.index("R61_NOTEBOOK_START_MONOTONIC"),
            self.code.index("pip"),
        )

if __name__ == "__main__":
    unittest.main()
