import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi import HTTPException

import main
from recommendation_rag import (
    CONCERNS,
    NO_RECOMMENDATION,
    RecommendationService,
    build_index,
    chunk_passage,
)


class FixedEncoder:
    def encode(self, texts, **_kwargs):
        return np.tile(np.asarray([[1.0, 0.0]], dtype=np.float32), (len(texts), 1))


def source_row(**overrides):
    row = {
        "text": "Verified passage text from the stated source edition.",
        "source_title": "Test edition",
        "edition": "Publicly accessible edition, 1900",
        "translator": "Translator A",
        "reference": "Sutra Sthana 1.2",
        "page": 12,
        "source_url": "https://example.org/source",
        "evidence_type": "traditional_classical_text",
        "concerns": ["acne"],
        "safety_cautions": ["Educational context only; not individualized medical advice."],
        "reviewed_recommendation": None,
        "recommendation_review_status": "not_approved",
        "safety_review_status": "not_approved",
        "safety_evidence": [],
    }
    row.update(overrides)
    return row


class RecommendationRagTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.corpus = self.root / "corpus.jsonl"
        self.index = self.root / "index.sqlite3"

    def tearDown(self):
        self.tempdir.cleanup()

    def write_corpus(self, *rows):
        self.corpus.write_text(
            "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
        )

    def test_chunking_keeps_overlapping_passage_context(self):
        chunks = chunk_passage("one two three four five six", max_words=4, overlap=1)
        self.assertEqual(chunks, ["one two three four", "four five six"])

    def test_index_retrieves_source_and_preserves_citation_fields(self):
        self.write_corpus(source_row())
        count = build_index(self.corpus, self.index, encoder=FixedEncoder(), max_words=100)
        self.assertEqual(count, 1)

        result = RecommendationService(self.index, encoder=FixedEncoder()).recommend("acne")

        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["message"], NO_RECOMMENDATION)
        self.assertEqual(result["recommendations"], [])
        passage = result["supporting_passages"][0]
        self.assertEqual(passage["text"], "Verified passage text from the stated source edition.")
        self.assertEqual(passage["reference"], "Sutra Sthana 1.2")
        self.assertEqual(passage["page"], 12)
        self.assertEqual(passage["translator"], "Translator A")
        self.assertEqual(passage["evidence_type"], "traditional_classical_text")
        self.assertEqual(passage["source_url"], "https://example.org/source")

    def test_only_approved_reviewed_text_can_be_returned_as_recommendation(self):
        reviewed = source_row(
            reviewed_recommendation="Reviewer-approved educational summary.",
            recommendation_review_status="approved",
            safety_review_status="approved",
            safety_evidence=[{
                "text": "Verified safety passage.",
                "source_title": "Modern safety reference",
                "edition": "Official safety publication, 2024",
                "reference": "Section 1",
                "source_url": "https://example.org/safety",
                "evidence_type": "modern_safety_guidance",
            }],
        )
        self.write_corpus(reviewed)
        build_index(self.corpus, self.index, encoder=FixedEncoder())
        result = RecommendationService(self.index, encoder=FixedEncoder()).recommend("acne")

        self.assertEqual(result["status"], "supported")
        self.assertEqual(
            result["recommendations"][0]["text"],
            "Reviewer-approved educational summary.",
        )
        self.assertEqual(
            result["recommendations"][0]["supporting_passages"][0]["reference"],
            "Sutra Sthana 1.2",
        )
        self.assertEqual(len(result["recommendations"][0]["safety_cautions"]), 1)
        self.assertEqual(
            result["recommendations"][0]["safety_evidence"][0]["source_title"],
            "Modern safety reference",
        )

    def test_corpus_rejects_unreviewed_recommendations_and_unsupported_concern(self):
        invalid = source_row(
            reviewed_recommendation="Unreviewed treatment advice.",
            recommendation_review_status="not_approved",
        )
        self.write_corpus(invalid)
        with self.assertRaisesRegex(ValueError, "approved recommendation"):
            build_index(self.corpus, self.index, encoder=FixedEncoder())

        valid = source_row()
        valid["concerns"] = ["dosha-inferred"]
        self.write_corpus(valid)
        with self.assertRaisesRegex(ValueError, "concern tags"):
            build_index(self.corpus, self.index, encoder=FixedEncoder())

    def test_empty_index_and_empty_concern_retrieval_are_explicit(self):
        self.write_corpus()
        build_index(self.corpus, self.index, encoder=FixedEncoder())
        service = RecommendationService(self.index, encoder=FixedEncoder())
        self.assertFalse(service.capabilities()["available"])
        self.assertEqual(service.recommend("redness")["status"], "unavailable_source")

        self.write_corpus(source_row())
        build_index(self.corpus, self.index, encoder=FixedEncoder())
        empty = service.recommend("pores")
        self.assertEqual(empty["status"], "insufficient_evidence")
        self.assertEqual(empty["message"], NO_RECOMMENDATION)
        self.assertEqual(empty["supporting_passages"], [])

    def test_all_supported_concerns_and_api_rejects_unknown_concern(self):
        self.assertEqual(set(CONCERNS), {"acne", "pigmentation", "redness", "wrinkles", "pores"})
        with self.assertRaises(HTTPException) as raised:
            main.treatment_recommendations(
                main.TreatmentRecommendationRequest(concern="dosha")
            )
        self.assertEqual(raised.exception.status_code, 422)

    def test_api_returns_retrieved_service_payload_without_classifier_inputs(self):
        class Service:
            def recommend(self, concern):
                return {
                    "status": "insufficient_evidence",
                    "concern": concern,
                    "message": NO_RECOMMENDATION,
                    "recommendations": [],
                    "supporting_passages": [],
                }

        from unittest.mock import patch

        with patch("main.get_recommendation_service", return_value=Service()):
            response = main.treatment_recommendations(
                main.TreatmentRecommendationRequest(concern="redness")
            )
        self.assertEqual(response["concern"], "redness")
        self.assertEqual(response["status"], "insufficient_evidence")
        self.assertEqual(response["recommendations"], [])

    def test_api_reports_embedding_failures_as_service_unavailable(self):
        from unittest.mock import patch

        class BrokenService:
            def recommend(self, _concern):
                raise RuntimeError("embedding model missing")

        with patch("main.get_recommendation_service", return_value=BrokenService()):
            with self.assertRaises(HTTPException) as raised:
                main.treatment_recommendations(
                    main.TreatmentRecommendationRequest(concern="acne")
                )
        self.assertEqual(raised.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
