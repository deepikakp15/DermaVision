import json
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from charaka_rag import (
    NO_VERIFIED_PASSAGE,
    CharakaTreatmentService,
    build_charaka_index,
    clean_ocr_text,
    chunk_text,
)


class StubEncoder:
    def encode(self, texts, **_kwargs):
        vectors = []
        for text in texts:
            vectors.append([1.0, 0.0] if "skin" in text.lower() else [0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


def page_record(page, *, quality="review", text=None, **kwargs):
    record = {
        "document_id": "charaka_samhita",
        "source_file": "charaka_samhita.pdf",
        "pdf_page": page,
        "printed_page": 21,
        "text": text or (("Traditional skin passage about skin texture and care. " * 12) + "[ 1.2 ]"),
        "extraction_method": "ocr_tesseract_local",
        "quality": quality,
        "chapter_heading": "Cikitsasthana",
        "verse_or_section_reference": "1.2",
        "edition_metadata": {"edition": None, "translator": None, "title": None},
    }
    record.update(kwargs)
    return record


class CharakaRagTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.pages = self.root / "pages.jsonl"
        self.report = self.root / "report.json"
        self.index = self.root / "index.sqlite3"
        self.report.write_text(json.dumps({"processing_complete": False, "page_count": 916, "completed_pages": 648}))

    def tearDown(self):
        self.tempdir.cleanup()

    def write_pages(self, *records):
        self.pages.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

    def write_remedies(self, *records):
        (self.root / "remedies.jsonl").write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")

    def build_index(self, **kwargs):
        return build_charaka_index(
            self.pages, self.report, self.index, encoder=StubEncoder(),
            remedies_path=self.root / "remedies.jsonl", **kwargs,
        )

    def test_cleaning_and_chunking_preserve_source_words(self):
        text = "  Exact OCR\r\n\r\n\r\npassage  "
        self.assertEqual(clean_ocr_text(text), "Exact OCR\n\npassage")
        chunks = chunk_text("word " * 190, max_words=150, overlap=30)
        self.assertEqual([len(c.split()) for c in chunks], [150, 70])

    def test_index_filters_empty_and_low_pages_and_preserves_citation_fields(self):
        acne_text = ("Traditional skin passage describes facial pimples and skin eruptions. " * 12) + "[ 1.2 ]"
        self.write_pages(page_record(1, quality="review", text=acne_text), page_record(2, quality="low", text="short"), page_record(3, quality="empty", text=""))
        info = self.build_index()
        self.assertGreater(info["indexed_chunks"], 0)
        self.assertEqual(info["verified_chunks"], 0)
        result = CharakaTreatmentService(self.index, encoder=StubEncoder()).retrieve("acne")
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["message"], NO_VERIFIED_PASSAGE)
        self.assertTrue(result["unverified_passages"])
        self.assertIn("pimples", result["unverified_passages"][0]["search_terms_found"])
        passage = result["supporting_passages"][0]
        self.assertEqual(passage["page"], 1)
        self.assertEqual(passage["printed_page"], 21)
        self.assertEqual(passage["reference"], "1.2")
        self.assertEqual(passage["verification_status"], "unverified_ocr")
        self.assertFalse(passage["can_support_treatment_claim"])
        self.assertTrue(result["source_report_incomplete"])

    def test_manually_verified_record_is_retrievable_with_citations(self):
        self.write_pages(page_record(9, manual_verification_status="verified", manual_verification_concerns=["pigmentation"]))
        self.build_index()
        result = CharakaTreatmentService(self.index, encoder=StubEncoder()).retrieve("pigmentation")
        self.assertEqual(result["status"], "retrieved_context")
        self.assertEqual(result["supporting_passages"][0]["verification_status"], "verified")
        self.assertEqual(result["supporting_passages"][0]["page"], 9)
        self.assertIsNone(result["answer"])

    def test_verified_remedies_are_concern_filtered_and_keep_source_fields(self):
        self.write_pages(page_record(2))
        base = {
            "original_passage": "Traditional skin passage about skin texture and care. " * 5,
            "source_title_candidate": "Charaka Samhita",
            "edition_metadata": {"edition": "Fourth Edition candidate", "translator": None},
            "sthana": "Cikitsasthana", "chapter_number": 7,
            "chapter_title": "Kustha", "pdf_page": 158, "printed_page": 125,
            "verse_or_section_reference_candidate": "1-3",
            "verse_or_section_reference": "7.1-3",
            "ingredients_explicit": ["source named ingredient"],
            "preparation_method": None,
            "application_or_administration": None,
            "dose": None, "frequency": None, "duration": None,
            "safe_for_facial_application": None,
            "instruction_safety_review_status": "not_assessed",
            "modern_evidence_status": "not_assessed",
            "verification_status": "verified",
            "can_support_treatment_claim": True,
        }
        self.write_remedies(
            {**base, "record_id": "pores-record", "reviewed_concerns": ["pores"]},
            {**base, "record_id": "acne-record", "reviewed_concerns": ["acne"]},
        )
        info = self.build_index()
        self.assertEqual(info["indexed_remedy_records"], 2)
        result = CharakaTreatmentService(self.index, encoder=StubEncoder()).retrieve("acne", top_k=1)
        self.assertEqual(result["status"], "retrieved_context")
        passage = result["supporting_passages"][0]
        self.assertEqual(passage["record_type"], "remedy")
        self.assertEqual(passage["page"], 158)
        self.assertEqual(passage["printed_page"], 125)
        self.assertEqual(passage["reference"], "7.1-3")
        self.assertEqual(passage["ingredients_explicit"], ["source named ingredient"])
        self.assertIsNone(passage["preparation_method"])
        self.assertIsNone(passage["application_or_administration"])
        self.assertIsNone(passage["dose"])
        self.assertEqual(passage["verified_concerns"], ["acne"])
        self.assertIn("recommendations", result)

    def test_needs_review_or_unsupported_remedy_never_supports_recommendation(self):
        self.write_pages(page_record(2))
        passage = "Traditional skin passage about skin texture and care. " * 5
        self.write_remedies(
            {"record_id": "review", "original_passage": passage, "reviewed_concerns": ["acne"],
             "verification_status": "needs_review", "can_support_treatment_claim": True, "pdf_page": 19},
            {"record_id": "unsupported", "original_passage": passage, "reviewed_concerns": ["acne"],
             "verification_status": "unsupported", "can_support_treatment_claim": True, "pdf_page": 20},
        )
        self.build_index()
        result = CharakaTreatmentService(self.index, encoder=StubEncoder()).retrieve("acne")
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["message"], NO_VERIFIED_PASSAGE)

    def test_verified_record_for_different_concern_is_not_substituted(self):
        self.write_pages(page_record(2, manual_verification_status="verified", manual_verification_concerns=["acne"]))
        self.build_index()
        result = CharakaTreatmentService(self.index, encoder=StubEncoder()).retrieve("pores")
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["supporting_passages"], [])

    def test_unrelated_query_below_retrieval_threshold_returns_no_passage(self):
        self.write_pages(page_record(1))
        self.build_index()
        result = CharakaTreatmentService(self.index, encoder=StubEncoder(), min_similarity=1.1).retrieve("acne")
        self.assertEqual(result["message"], NO_VERIFIED_PASSAGE)
        self.assertEqual(result["supporting_passages"], [])

    def test_missing_embedding_model_fails_gracefully(self):
        self.write_pages(page_record(1, manual_verification_status="verified"))
        self.build_index()
        service = CharakaTreatmentService(self.index)
        with patch("charaka_rag._load_encoder", side_effect=RuntimeError("embedding model missing")):
            with self.assertRaisesRegex(RuntimeError, "embedding model missing"):
                service.retrieve("acne")

    def test_optional_ollama_requires_citations_from_retrieved_verified_pages(self):
        service = CharakaTreatmentService(self.index)
        passage = {"page": 9, "text": "A verified source excerpt."}
        with patch.dict("os.environ", {"DERMAVISION_CHARAKA_LLM_MODEL": "qwen2.5:1.5b"}):
            with patch("charaka_rag.urllib.request.urlopen", return_value=io.BytesIO(b'{"response":"Summary [PDF p. 9]."}')):
                self.assertEqual(service._ollama_answer("acne", [passage]), "Summary [PDF p. 9].")
            with patch("charaka_rag.urllib.request.urlopen", return_value=io.BytesIO(b'{"response":"Summary [PDF p. 999]."}')):
                self.assertIsNone(service._ollama_answer("acne", [passage]))

if __name__ == "__main__":
    unittest.main()
