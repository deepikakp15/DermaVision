import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


class FakePage:
    def __init__(self, number):
        self.number = number

    def get_text(self, *_args, **_kwargs):
        return f"page {self.number} text"


class FakeDocument:
    metadata = {"title": "Test edition"}

    def __init__(self, count=5):
        self.pages = [FakePage(i) for i in range(1, count + 1)]

    def __len__(self):
        return len(self.pages)

    def __getitem__(self, index):
        return self.pages[index]

    def close(self):
        pass


class CharakaIngestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fake_fitz = types.ModuleType("fitz")
        fake_fitz.Page = FakePage
        fake_fitz.open = lambda _path: FakeDocument()
        spec = importlib.util.spec_from_file_location("ingest_charaka_pdf_tested", Path(__file__).parents[1] / "ingest_charaka_pdf.py")
        cls.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"fitz": fake_fitz}):
            spec.loader.exec_module(cls.module)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.pdf = self.root / "source.pdf"
        self.pdf.write_bytes(b"fake pdf")
        self.out = self.root / "out"

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def processor(page, _page_number):
        return f"text from {page.number}", False, None

    def records(self):
        path = self.out / "charaka_pages.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_interruption_preserves_completed_pages_and_report(self):
        def stop_on_second(page, number):
            if number == 2:
                raise KeyboardInterrupt
            return self.processor(page, number)

        status = self.module.process_pdf(self.pdf, self.out, page_processor=stop_on_second)
        self.assertEqual(status, 130)
        self.assertEqual([r["pdf_page"] for r in self.records()], [1])
        report = json.loads((self.out / "charaka_extraction_report.json").read_text())
        self.assertEqual(report["completed_pages"], 1)
        self.assertEqual(report["failures"][0]["pdf_page"], 2)

    def test_resume_continues_after_last_committed_page(self):
        self.module.process_pdf(self.pdf, self.out, page_limit=2, page_processor=self.processor)
        self.module.process_pdf(self.pdf, self.out, page_limit=2, page_processor=self.processor)
        self.assertEqual([r["pdf_page"] for r in self.records()], [1, 2, 3, 4])

    def test_duplicate_tail_is_removed_before_resume(self):
        self.module.process_pdf(self.pdf, self.out, page_limit=1, page_processor=self.processor)
        path = self.out / "charaka_pages.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            stream.write(path.read_text(encoding="utf-8"))
        self.module.process_pdf(self.pdf, self.out, page_limit=1, page_processor=self.processor)
        self.assertEqual([r["pdf_page"] for r in self.records()], [1, 2])

    def test_page_failure_still_writes_report(self):
        def fail(_page, _number):
            raise RuntimeError("page decode failed")

        status = self.module.process_pdf(self.pdf, self.out, page_processor=fail)
        self.assertEqual(status, 1)
        report = json.loads((self.out / "charaka_extraction_report.json").read_text())
        self.assertEqual(report["completed_pages"], 0)
        self.assertIn("page decode failed", report["failures"][0]["error"])


if __name__ == "__main__":
    unittest.main()
