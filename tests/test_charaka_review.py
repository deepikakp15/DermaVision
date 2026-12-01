import json
import tempfile
import unittest
from pathlib import Path

import pymupdf

from charaka_review import (
    ReviewValidationError,
    list_review_candidates,
    load_review_overlays,
    matched_concern_terms,
    save_review_decision,
    unverified_treatment_passages,
)


class CharakaReviewTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.pages = self.root / "pages.jsonl"
        self.remedies = self.root / "remedies.jsonl"
        self.report = self.root / "report.json"
        self.pdf = self.root / "source.pdf"
        self.reviews = self.root / "reviews.jsonl"
        self.passage = "The source describes Pidaka and a paste made with Chandana. [ 12-14 ]"
        page = {
            "pdf_page": 12,
            "printed_page": 8,
            "text": f"Cikitsasthana Chapter VII Kustha\n\n{self.passage}\n\nFollowing context.",
            "quality": "review",
            "extraction_method": "ocr_tesseract_local",
            "edition_metadata": {"title": "Charaka Samhita", "edition": "Fourth Edition candidate"},
        }
        candidate = {
            "record_id": "candidate-12",
            "candidate_concern": "acne",
            "reviewed_concerns": [],
            "traditional_condition_term_candidate": "Pidaka",
            "search_terms_found": ["Pidaka"],
            "sthana": "Cikitsasthana",
            "chapter_number": 7,
            "chapter_title": "Kustha",
            "pdf_page": 12,
            "printed_page": 8,
            "verse_or_section_reference_candidate": "12-14",
            "original_passage": self.passage,
            "surrounding_context": page["text"],
            "ingredients_explicit": [],
            "extracted_field_candidates": [],
            "ocr_quality": "review",
            "extraction_method": "ocr_tesseract_local",
            "verification_status": "needs_review",
            "source_title_candidate": "Charaka Samhita",
            "edition_metadata": page["edition_metadata"],
        }
        self.pages.write_text(json.dumps(page) + "\n", encoding="utf-8")
        self.remedies.write_text(json.dumps(candidate) + "\n", encoding="utf-8")
        self.report.write_text(json.dumps({"page_count": 12, "completed_pages": 12, "processing_complete": True}), encoding="utf-8")
        source_pdf = pymupdf.open()
        for _ in range(12):
            source_pdf.new_page()
        source_pdf.save(self.pdf)
        source_pdf.close()

    def tearDown(self):
        self.tempdir.cleanup()

    def save(self, decision):
        return save_review_decision(
            "candidate-12", decision, pages_path=self.pages, remedies_path=self.remedies,
            report_path=self.report, pdf_path=self.pdf, reviews_path=self.reviews,
        )

    def test_candidate_search_preserves_page_context_and_unreviewed_status(self):
        result = list_review_candidates(
            query="Pidaka", pages_path=self.pages, remedies_path=self.remedies,
            report_path=self.report, reviews_path=self.reviews,
        )
        self.assertEqual(result["total"], 1)
        candidate = result["items"][0]
        self.assertEqual(candidate["record_id"], "candidate-12")
        self.assertEqual(candidate["pdf_page"], 12)
        self.assertEqual(candidate["printed_page"], 8)
        self.assertEqual(candidate["review_status"], "needs_review")
        self.assertIn("Following context", candidate["surrounding_context"])
        self.assertFalse(candidate["can_support_treatment_claim"])

    def test_traditional_terms_require_concern_context(self):
        self.assertIn("yuvanapidika", matched_concern_terms("acne", "Yuvanapidika is named in the passage."))
        self.assertEqual(matched_concern_terms("acne", "Fever symptoms include pimples and reduced appetite."), [])
        self.assertIn("vyanga", matched_concern_terms("pigmentation", "Vyanga (freckles) is named."))
        self.assertEqual(matched_concern_terms("pigmentation", "The passage mentions complexion in general."), [])
        self.assertIn("vali", matched_concern_terms("wrinkles", "Vali is mentioned in the verse."))
        self.assertEqual(matched_concern_terms("redness", "Pitta and Rakta are mentioned."), [])
        self.assertIn("pitta", matched_concern_terms("redness", "Pitta with burning skin redness is described."))
        self.assertEqual(matched_concern_terms("pores", "This passage describes skin texture."), [])
        self.assertIn("pores", matched_concern_terms("pores", "Facial pores are described."))

    def test_unverified_treatment_passage_keeps_citation_and_never_claims_support(self):
        passages = unverified_treatment_passages(
            "acne", pages_path=self.pages, remedies_path=self.remedies,
            report_path=self.report, reviews_path=self.reviews,
        )
        self.assertTrue(passages)
        passage = passages[0]
        self.assertEqual(passage["page"], 12)
        self.assertEqual(passage["printed_page"], 8)
        self.assertEqual(passage["verification_status"], "unverified_ocr")
        self.assertFalse(passage["can_support_treatment_claim"])
        self.assertIn("Pidaka", passage["text"])

    def test_verified_decision_persists_only_with_exact_source_and_confirmations(self):
        decision = {
            "status": "verified",
            "reviewed_claim": "The source describes Pidaka",
            "reviewed_concerns": ["acne"],
            "verification_checks": {
                "passage_confirmed": True,
                "citation_confirmed": True,
                "claim_supported": True,
            },
            "ingredients_explicit": ["Chandana"],
            "preparation_method": "a paste made with Chandana",
            "reviewed_reference": "12-14",
        }
        saved = self.save(decision)
        overlays = load_review_overlays(self.reviews, self.pages, self.remedies)
        self.assertTrue(saved["can_support_treatment_claim"])
        self.assertEqual(overlays["candidate-12"]["status"], "verified")
        self.assertEqual(overlays["candidate-12"]["reviewed_concerns"], ["acne"])
        listed = list_review_candidates(
            concern="acne", status="verified", pages_path=self.pages,
            remedies_path=self.remedies, report_path=self.report, reviews_path=self.reviews,
        )
        self.assertEqual(listed["total"], 1)
        self.assertEqual(listed["items"][0]["ingredients_explicit"], ["Chandana"])

    def test_verification_rejects_missing_checks_and_fabricated_claim_fields(self):
        incomplete = self.save_decision("The source describes Pidaka", checks=False)
        self.assertRaises(ReviewValidationError, self.save, incomplete)
        fabricated = self.save_decision("This passage cures acne", checks=True)
        self.assertRaises(ReviewValidationError, self.save, fabricated)
        fabricated_ingredient = self.save_decision("The source describes Pidaka", checks=True)
        fabricated_ingredient["ingredients_explicit"] = ["Manjistha"]
        self.assertRaises(ReviewValidationError, self.save, fabricated_ingredient)
        self.assertFalse(self.reviews.exists())

    def test_review_states_persist_without_promoting_claims(self):
        for status in ("needs_review", "rejected"):
            saved = self.save({"status": status, "reviewed_concerns": ["acne"]})
            self.assertEqual(saved["review_status"], status)
            self.assertFalse(saved["can_support_treatment_claim"])
        self.assertEqual(load_review_overlays(self.reviews, self.pages, self.remedies)["candidate-12"]["status"], "rejected")

    def test_source_change_invalidates_saved_verification(self):
        self.save({
            "status": "verified",
            "reviewed_claim": "The source describes Pidaka",
            "reviewed_concerns": ["acne"],
            "verification_checks": {"passage_confirmed": True, "citation_confirmed": True, "claim_supported": True},
        })
        page = json.loads(self.pages.read_text(encoding="utf-8"))
        page["text"] += " changed"
        self.pages.write_text(json.dumps(page) + "\n", encoding="utf-8")
        self.assertEqual(load_review_overlays(self.reviews, self.pages, self.remedies), {})

    @staticmethod
    def save_decision(claim, checks):
        return {
            "status": "verified",
            "reviewed_claim": claim,
            "reviewed_concerns": ["acne"],
            "verification_checks": {
                "passage_confirmed": checks,
                "citation_confirmed": checks,
                "claim_supported": checks,
            },
        }


if __name__ == "__main__":
    unittest.main()