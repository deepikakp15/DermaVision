from __future__ import annotations

import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

import httpx
from fastapi import HTTPException
from pydantic import ValidationError

import main
import nearby_clinics as clinics


def provider_response(body, status_code=200):
    return httpx.Response(status_code, json=body)


def tagged_node(element_id, name, latitude, longitude, **tags):
    return {
        "type": "node",
        "id": element_id,
        "lat": latitude,
        "lon": longitude,
        "tags": {"name": name, "healthcare:speciality": "dermatology", **tags},
    }


class NearbyClinicServiceTests(unittest.TestCase):
    def setUp(self):
        clinics._CLIENT_REQUESTS.clear()
        clinics._DAILY_REQUESTS = 0

    def _request(self, **payload):
        request = SimpleNamespace(client=SimpleNamespace(host=f"test-{uuid.uuid4()}"))
        return clinics.search_nearby_clinics(clinics.ClinicSearchRequest(**payload), request)

    def test_coordinate_validation_rejects_out_of_range_and_non_finite_values(self):
        with self.assertRaises(ValidationError):
            clinics.ClinicSearchRequest(latitude=91, longitude=0)
        self.assertFalse(clinics._valid_coordinates(float("nan"), 0))
        self.assertFalse(clinics._valid_coordinates(0, float("inf")))
        self.assertFalse(clinics._valid_coordinates(True, 0))

    def test_haversine_distance_matches_known_equatorial_distance(self):
        distance = clinics.haversine_distance_meters(0, 0, 0, 1)
        self.assertAlmostEqual(distance, 111_195, delta=2)

    def test_radius_is_inclusive_at_8000_metres_and_excludes_outside(self):
        boundary_longitude = math.degrees(
            clinics.MAX_RADIUS_METERS / clinics.EARTH_RADIUS_METERS
        )
        records = [
            tagged_node(1, "Boundary Clinic", 0, boundary_longitude),
            tagged_node(
                2,
                "Outside Clinic",
                0,
                math.degrees((clinics.MAX_RADIUS_METERS + 1) / clinics.EARTH_RADIUS_METERS),
            ),
        ]
        result = clinics._normalize_clinics(records, 0, 0)
        self.assertEqual([clinic["name"] for clinic in result], ["Boundary Clinic"])
        self.assertEqual(result[0]["distance_meters"], 8_000)

    def test_results_are_sorted_deduplicated_and_invalid_records_are_skipped(self):
        records = [
            tagged_node(1, "Far Clinic", 0, 0.04),
            {
                "type": "way",
                "id": 2,
                "center": {"lat": 0, "lon": 0.01},
                "tags": {
                    "name": "Near Clinic",
                    "healthcare": "specialist",
                    "healthcare:speciality": "dermatology",
                    "addr:street": "Maple Road",
                },
            },
            tagged_node(3, "Near Clinic", 0, 0.01),
            tagged_node(4, "Outside Clinic", 0, 0.08),
            {"type": "node", "id": 5, "lat": 100, "lon": 0, "tags": {"name": "Bad"}},
            {"type": "node", "id": 6, "lat": 0, "lon": 0, "tags": {"name": "Unconfirmed"}},
            tagged_node(7, "", 0, 0.002),
            {"type": "broken"},
        ]
        result = clinics._normalize_clinics(records, 0, 0)
        self.assertEqual([item["name"] for item in result], ["Near Clinic", "Far Clinic"])
        self.assertEqual(result[0]["address"], "Maple Road")
        self.assertTrue(all(item["distance_meters"] <= 8_000 for item in result))

    def test_missing_optional_fields_remain_null_without_fabrication(self):
        result = clinics._normalize_clinics([tagged_node(1, "Specialist", 0, 0)], 0, 0)
        self.assertEqual(len(result), 1)
        for field in ("address", "phone", "website", "opening_hours"):
            self.assertIsNone(result[0][field])
        self.assertEqual(result[0]["specialty"], "Dermatology")

    def test_empty_provider_results_are_returned_as_empty_without_radius_expansion(self):
        with patch("nearby_clinics._search_overpass", return_value=[]):
            result = self._request(latitude=12.5, longitude=77.6)
        self.assertEqual(result["count"], 0)
        self.assertEqual(result["clinics"], [])
        self.assertEqual(result["radius_meters"], 8_000)
        self.assertEqual(result["search_kind"], "device_location")

    def test_coordinate_and_locality_modes_must_be_exclusive(self):
        request = SimpleNamespace(client=SimpleNamespace(host="test-invalid"))
        payload = clinics.ClinicSearchRequest(latitude=0, longitude=0, locality="Somewhere")
        with self.assertRaises(HTTPException) as raised:
            clinics.search_nearby_clinics(payload, request)
        self.assertEqual(raised.exception.status_code, 422)

    def test_manual_locality_geocodes_then_searches_and_returns_area_context(self):
        locality = f"Test locality {uuid.uuid4()}"
        with patch.object(clinics, "_LAST_NOMINATIM_REQUEST", 0.0), patch(
            "nearby_clinics.httpx.get",
            return_value=provider_response(
                [{"lat": "12.97", "lon": "77.59", "display_name": "Test Area, Example City"}]
            ),
        ) as geocode, patch(
            "nearby_clinics.httpx.post",
            return_value=provider_response({"elements": []}),
        ) as overpass:
            result = self._request(locality=locality)
        self.assertEqual(result["searched_area"], "Test Area, Example City")
        self.assertEqual(result["search_kind"], "locality")
        self.assertEqual(result["count"], 0)
        self.assertEqual(geocode.call_args.kwargs["params"]["q"], locality)
        query = overpass.call_args.kwargs["data"]["data"]
        self.assertIn("around:8000,12.9700000,77.5900000", query)
        self.assertNotIn("image", query.casefold())

    def test_nominatim_timeout_is_reported_without_fallback_data(self):
        with patch.object(clinics, "_LAST_NOMINATIM_REQUEST", 0.0), patch(
            "nearby_clinics.httpx.get", side_effect=httpx.TimeoutException("timeout")
        ):
            with self.assertRaises(HTTPException) as raised:
                self._request(locality=f"Timeout locality {uuid.uuid4()}")
        self.assertEqual(raised.exception.status_code, 504)

    def test_overpass_timeout_and_upstream_failure_are_reported(self):
        with patch(
            "nearby_clinics.httpx.post", side_effect=httpx.TimeoutException("timeout")
        ):
            with self.assertRaises(HTTPException) as timeout:
                clinics._search_overpass(0, 0)
        self.assertEqual(timeout.exception.status_code, 504)
        with patch(
            "nearby_clinics.httpx.post", return_value=provider_response({}, status_code=503)
        ):
            with self.assertRaises(HTTPException) as failure:
                clinics._search_overpass(0, 0)
        self.assertEqual(failure.exception.status_code, 502)

    def test_search_route_does_not_depend_on_analysis_or_reconstruction(self):
        with patch.object(main, "analyze", side_effect=AssertionError("analysis called")), patch.object(
            main, "reconstruction_capabilities", side_effect=AssertionError("reconstruction called")
        ), patch("nearby_clinics._search_overpass", return_value=[]):
            result = self._request(latitude=0, longitude=0)
        self.assertEqual(result["count"], 0)
        paths = main.app.openapi()["paths"]
        self.assertIn("/api/clinics/search", paths)


if __name__ == "__main__":
    unittest.main()