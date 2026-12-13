"""Exercise the output comparison without either external executable."""

import io
import sys
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import conformance_matrix as matrix


class ComparisonTests(unittest.TestCase):
    def compare(self, left, right, mode="paf", limit=80):
        def producer(command, **kwargs):
            text = left if command[0] == "left" else right
            return nullcontext(SimpleNamespace(stdout=io.StringIO(text, newline=None), returncode=0))

        case = matrix.Case("test", "case", mode, [])
        log = io.StringIO()
        with patch.object(matrix.subprocess, "Popen", producer), redirect_stdout(log):
            ok = matrix.check_case(case, Path("left"), Path("right"), limit)
        return ok, log.getvalue()

    def test_identical_blocks_skip_normalization(self):
        text = "x" * (1024 * 1024 + 1) + "\nlast"
        with patch.object(matrix, "normalize", side_effect=AssertionError):
            self.assertEqual(self.compare(text, text, "paf-core"), (True, "ok\ttest\tcase\n"))

    def test_late_mismatch_keeps_diff_context_and_limit(self):
        prefix = "x" * (1024 * 1024 - 1) + "\n"
        ok, report = self.compare(prefix + "first\n", prefix + "second\n")
        self.assertFalse(ok)
        self.assertIn(" " + prefix + "-first\n+second\n", report)
        self.assertEqual(
            self.compare("a", "b", limit=1),
            (False, "FAIL\ttest\tcase\n--- C minimap2\n... diff truncated ...\n"),
        )

    def test_empty_lines_headers_and_trailing_records(self):
        self.assertTrue(self.compare("", "\n\n")[0])
        self.assertTrue(self.compare("a\r\nb\r", "a\nb")[0])
        self.assertTrue(self.compare("@PG a\nsame", "@PG b\nsame\n", "sam-header")[0])
        self.assertFalse(self.compare("@SQ a\nsame", "@SQ b\nsame\n", "sam-header")[0])
        self.assertFalse(self.compare("same\nextra", "same\n")[0])
        self.assertFalse(self.compare("", "extra")[0])

    def test_global_sort_across_blocks(self):
        long_line = "x" * (1024 * 1024 + 1)
        self.assertTrue(self.compare(long_line + "\nz", "z\n" + long_line, "paf-overlap-core")[0])

    def test_nonzero_status_is_not_a_match(self):
        case = matrix.Case("test", "case", "paf", ["-c", "raise SystemExit(7)"])
        with self.assertRaisesRegex(RuntimeError, "exited 7"):
            matrix.check_case(case, Path(sys.executable), Path(sys.executable), 80)


if __name__ == "__main__":
    unittest.main()
