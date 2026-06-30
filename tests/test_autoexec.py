import argparse
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import autoexec


class AutoExecTests(unittest.TestCase):
    def test_parse_nvidia_smi_csv(self):
        output = """0, NVIDIA A100, 1024, 40960
1, NVIDIA A100, 20480, 40960
"""

        self.assertEqual(
            autoexec.parse_nvidia_smi_csv(output),
            [
                {
                    "index": 0,
                    "name": "NVIDIA A100",
                    "free_mb": 1024,
                    "total_mb": 40960,
                },
                {
                    "index": 1,
                    "name": "NVIDIA A100",
                    "free_mb": 20480,
                    "total_mb": 40960,
                },
            ],
        )

    def test_choose_gpu_selects_most_free_memory(self):
        with mock.patch(
            "autoexec.query_gpus",
            return_value=[
                {"index": 0, "name": "GPU 0", "free_mb": 100, "total_mb": 1000},
                {"index": 1, "name": "GPU 1", "free_mb": 900, "total_mb": 1000},
            ],
        ):
            self.assertEqual(autoexec.choose_gpu(None), "1")

    def test_create_wrapper_replaces_script_cuda_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "job.sh"
            script.write_text(
                "echo before\nexport CUDA_VISIBLE_DEVICES=0\necho $CUDA_VISIBLE_DEVICES\n",
                encoding="utf-8",
            )

            wrapper = autoexec.create_wrapper(script, "3", keep_script_cuda=False)
            content = wrapper.read_text(encoding="utf-8")

            self.assertIn("export CUDA_VISIBLE_DEVICES=3", content)
            self.assertIn("# autoexec skipped original CUDA setting", content)
            self.assertNotIn("\nexport CUDA_VISIBLE_DEVICES=0\n", content)

    def test_run_scripts_stops_after_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            marker = tmp_path / "marker.txt"
            first = tmp_path / "first.sh"
            second = tmp_path / "second.sh"
            first.write_text("exit 7\n", encoding="utf-8")
            second.write_text(f"echo ran > {marker}\n", encoding="utf-8")

            args = argparse.Namespace(
                scripts=[str(first), str(second)],
                use_cuda=False,
                gpu=None,
                keep_script_cuda=False,
                shell="bash",
                log_dir=None,
                continue_on_error=False,
            )

            cwd = Path.cwd()
            try:
                os.chdir(tmp)
                self.assertEqual(autoexec.run_scripts(args), 7)
            finally:
                os.chdir(cwd)

            self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
