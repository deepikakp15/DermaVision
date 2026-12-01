import json
import tempfile
import unittest
from pathlib import Path

from charaka_remedy_extraction import RESEARCH_LEADS, _resolve_chapters, extract_review_records


def page(number, text, **extra):
    return {
        "pdf_page": number,
        "printed_page": None,
        "text": text,
        "quality": "review",
        "extraction_method": "ocr_tesseract_local",
        "edition_metadata": {"title": None, "edition": None, "translator": None},
        **extra,
    }


class CharakaRemedyExtractionTests(unittest.TestCase):
    def test_extracts_target_chapter_context_with_page_and_review_metadata(self):
        pages = [
            page(40, "CHAPTER VIII On treatment of Kustha and skin disorders. Pimples and rashes are mentioned. [ 12-14 ]"),
            page(41, "126 CARAKA-SAMHITA\nA longer OCR passage about skin eruptions, herbs and traditional preparation which must be checked against the original scan. [ 15 ]"),
            page(42, "CHAPTER IX On treatment of Rajayaksma (phthisis)."),
        ]
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "pages.jsonl"
            source.write_text("\n".join(json.dumps(row) for row in pages), encoding="utf-8")
            records, report = extract_review_records(source)
        chapter = next(item for item in report["chapters"] if item["key"] == "cikitsa_7_kustha")
        self.assertEqual(chapter["pdf_pages"], [40, 41])
        self.assertEqual(chapter["chapter_number"], 8)
        self.assertTrue(chapter["numbering_differs_from_research_lead"])
        self.assertEqual(report["awaiting_review"], len(records))
        acne_records = [row for row in records if row["sthana"] == "Cikitsasthana" and row["chapter_number"] == 8]
        self.assertTrue(acne_records)
        record = acne_records[0]
        self.assertEqual(record["pdf_page"], 40)
        self.assertEqual(record["printed_page"], None)
        self.assertEqual(record["verification_status"], "needs_review")
        self.assertFalse(record["can_support_treatment_claim"])
        self.assertEqual(record["reviewed_concerns"], [])
        self.assertIsNone(record["preparation_method"])
        self.assertIsNone(record["application_or_administration"])
        self.assertIsNone(record["dose"])
        self.assertIn("pimples", record["original_passage"].lower())

    def test_printed_page_is_read_from_source_header_without_guessing(self):
        pages = [
            page(158, "CHAPTER VII On treatment of Kustha including skin disorders."),
            page(159, "126 CARAKA-SAMHITA\nPimples and skin eruptions are described in this cited passage with enough OCR context for review. [ 22-24 ]"),
            page(160, "CHAPTER VIII On treatment of Rajayaksma."),
        ]
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "pages.jsonl"
            source.write_text("\n".join(json.dumps(row) for row in pages), encoding="utf-8")
            records, _ = extract_review_records(source)
        cited = next(record for record in records if record["pdf_page"] == 159)
        self.assertEqual(cited["printed_page"], 126)
        self.assertEqual(cited["verse_or_section_reference_candidate"], "22-24")

    def test_chapter_resolution_reports_unavailable_sections_and_number_changes(self):
        resolved = _resolve_chapters([
            page(38, "First quarter of the chapter on rasayana (promotive treatment)."),
            page(39, "Here ends the chapter on Rasdyana."),
            page(50, "CHAPTER VIII On treatment of Kustha (skin disorders)."),
            page(51, "CHAPTER IX On treatment of Rajayaksma (phthisis)."),
            page(70, "CHAPTER XXI On treatment of Visarpa (erysipelas)."),
            page(71, "CHAPTER XXII On treatment of Trsna."),
        ])
        kustha = next(row for row in resolved if row["key"] == "cikitsa_7_kustha")
        self.assertEqual(kustha["actual_chapter_number"], 8)
        self.assertNotEqual(kustha["actual_chapter_number"], kustha["chapter_number"])
        sutra_lead = next(row for row in RESEARCH_LEADS if "Sutrasthana chapter 4" in row["lead"])
        self.assertEqual(sutra_lead["status"], "not_in_this_volume")


if __name__ == "__main__":
    unittest.main()
