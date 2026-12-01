from __future__ import annotations

from collections import deque
from datetime import date
import math
import os
import re
import threading
import time
from typing import Any
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

router = APIRouter(prefix="/api/clinics", tags=["clinics"])
MAX_RADIUS_METERS = 8_000
EARTH_RADIUS_METERS = 6_371_008.8
REQUEST_TIMEOUT_SECONDS = 12.0
NOMINATIM_INTERVAL_SECONDS = 1.1
NOMINATIM_DEFAULT_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_DEFAULT_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "DermaVision/1.0 (end-user requested nearby dermatology search)"
_RATE_LOCK = threading.Lock()
_NOMINATIM_LOCK = threading.Lock()
_CLIENT_REQUESTS: dict[str, deque[float]] = {}
_DAILY_REQUESTS = 0
_REQUEST_DAY = date.today()
_LAST_NOMINATIM_REQUEST = 0.0
_GEOCODE_CACHE: dict[str, tuple[float, float, float, str]] = {}


class ClinicSearchRequest(BaseModel):
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    locality: str | None = Field(default=None, min_length=2, max_length=120)


def haversine_distance_meters(
    latitude_a: float, longitude_a: float, latitude_b: float, longitude_b: float
) -> float:
    lat_a, lat_b = math.radians(latitude_a), math.radians(latitude_b)
    delta_lat = lat_b - lat_a
    delta_lon = math.radians(longitude_b - longitude_a)
    haversine = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat_a) * math.cos(lat_b) * math.sin(delta_lon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_METERS * math.asin(min(1.0, math.sqrt(haversine)))


def _valid_coordinates(latitude: Any, longitude: Any) -> bool:
    return (
        isinstance(latitude, (int, float))
        and not isinstance(latitude, bool)
        and isinstance(longitude, (int, float))
        and not isinstance(longitude, bool)
        and math.isfinite(latitude)
        and math.isfinite(longitude)
        and -90 <= latitude <= 90
        and -180 <= longitude <= 180
    )


def _check_request_rate(client_key: str) -> None:
    global _DAILY_REQUESTS, _REQUEST_DAY
    now = time.monotonic()
    today = date.today()
    with _RATE_LOCK:
        if today != _REQUEST_DAY:
            _REQUEST_DAY = today
            _DAILY_REQUESTS = 0
        recent = _CLIENT_REQUESTS.setdefault(client_key, deque())
        while recent and now - recent[0] >= 60:
            recent.popleft()
        if len(recent) >= 10:
            raise HTTPException(status_code=429, detail="Clinic search limit reached. Try again shortly.")
        if _DAILY_REQUESTS >= 90:
            raise HTTPException(status_code=503, detail="The public map search is temporarily at capacity.")
        recent.append(now)
        _DAILY_REQUESTS += 1


def _configured_provider_url(name: str, default: str) -> str:
    value = os.getenv(name, default).strip()
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.netloc:
        raise HTTPException(status_code=503, detail="Clinic search provider is not configured safely.")
    return value


def _geocode_locality(locality: str) -> tuple[float, float, str]:
    global _LAST_NOMINATIM_REQUEST
    cache_key = " ".join(locality.casefold().split())
    cached = _GEOCODE_CACHE.get(cache_key)
    now = time.monotonic()
    if cached and now - cached[0] < 6 * 60 * 60:
        return cached[1], cached[2], cached[3]

    endpoint = _configured_provider_url("CLINIC_NOMINATIM_URL", NOMINATIM_DEFAULT_URL)
    try:
        with _NOMINATIM_LOCK:
            delay = NOMINATIM_INTERVAL_SECONDS - (time.monotonic() - _LAST_NOMINATIM_REQUEST)
            if delay > 0:
                time.sleep(delay)
            response = httpx.get(
                endpoint,
                params={"q": locality, "format": "jsonv2", "limit": "1", "addressdetails": "1"},
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            _LAST_NOMINATIM_REQUEST = time.monotonic()
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Locality lookup timed out. Retry the search.") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="Locality lookup is temporarily unavailable.") from exc
    if response.status_code == 429:
        raise HTTPException(status_code=503, detail="Locality lookup is busy. Retry in a moment.")
    if response.status_code >= 500 or response.status_code < 200:
        raise HTTPException(status_code=502, detail="Locality lookup is temporarily unavailable.")
    try:
        places = response.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="Locality lookup returned invalid data.") from exc
    if not isinstance(places, list) or not places:
        raise HTTPException(status_code=404, detail="No matching locality was found. Try a nearby area or city.")
    place = places[0]
    if not isinstance(place, dict):
        raise HTTPException(status_code=502, detail="Locality lookup returned invalid data.")
    try:
        latitude = float(place.get("lat"))
        longitude = float(place.get("lon"))
    except (TypeError, ValueError):
        raise HTTPException(status_code=502, detail="Locality lookup returned invalid coordinates.")
    if not _valid_coordinates(latitude, longitude):
        raise HTTPException(status_code=502, detail="Locality lookup returned invalid coordinates.")
    display_name = place.get("display_name")
    area_name = display_name.strip() if isinstance(display_name, str) else ""
    if not area_name:
        area_name = locality
    _GEOCODE_CACHE[cache_key] = (time.monotonic(), latitude, longitude, area_name)
    if len(_GEOCODE_CACHE) > 128:
        oldest_key = min(_GEOCODE_CACHE, key=lambda key: _GEOCODE_CACHE[key][0])
        _GEOCODE_CACHE.pop(oldest_key, None)
    return latitude, longitude, area_name


def _overpass_query(latitude: float, longitude: float) -> str:
    lat = f"{latitude:.7f}"
    lon = f"{longitude:.7f}"
    return (
        "[out:json][timeout:10];("
        f'nwr(around:{MAX_RADIUS_METERS},{lat},{lon})["healthcare"="dermatologist"];'
        f'nwr(around:{MAX_RADIUS_METERS},{lat},{lon})["healthcare:speciality"~"(^|[;,])\\s*dermatology|dermatologist\\s*([;,]|$)",i];'
        ");out center tags;"
    )


def _is_dermatology_practice(tags: dict[str, Any]) -> bool:
    healthcare = tags.get("healthcare")
    if isinstance(healthcare, str) and healthcare.casefold() == "dermatologist":
        return True
    speciality = tags.get("healthcare:speciality")
    if not isinstance(speciality, str):
        return False
    return any(
        item.strip().casefold() in {"dermatology", "dermatologist"}
        for item in re.split(r"[;,]", speciality)
    )


def _address_from_tags(tags: dict[str, Any]) -> str | None:
    parts: list[str] = []
    for key in (
        "addr:housenumber",
        "addr:street",
        "addr:suburb",
        "addr:neighbourhood",
        "addr:city",
        "addr:town",
        "addr:village",
        "addr:state",
        "addr:postcode",
        "addr:country",
    ):
        value = tags.get(key)
        if isinstance(value, str) and value.strip() and value.strip() not in parts:
            parts.append(value.strip())
    return ", ".join(parts) or None


def _optional_tag(tags: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = tags.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _normalize_clinics(elements: Any, latitude: float, longitude: float) -> list[dict[str, Any]]:
    if not isinstance(elements, list):
        raise HTTPException(status_code=502, detail="Clinic provider returned invalid results.")
    clinics: list[dict[str, Any]] = []
    seen_ids: set[tuple[str, Any]] = set()
    seen_places: set[tuple[str, float, float]] = set()
    for element in elements:
        if not isinstance(element, dict):
            continue
        element_type, element_id = element.get("type"), element.get("id")
        tags = element.get("tags")
        if element_type not in {"node", "way", "relation"} or not isinstance(tags, dict):
            continue
        if not _is_dermatology_practice(tags):
            continue
        name = _optional_tag(tags, "name", "name:en")
        if not name:
            continue
        point = element if element_type == "node" else element.get("center")
        if not isinstance(point, dict):
            point = element
        clinic_latitude, clinic_longitude = point.get("lat"), point.get("lon")
        if not _valid_coordinates(clinic_latitude, clinic_longitude):
            continue
        distance = haversine_distance_meters(latitude, longitude, clinic_latitude, clinic_longitude)
        if distance > MAX_RADIUS_METERS:
            continue
        place_key = (name.casefold().strip(), round(clinic_latitude, 5), round(clinic_longitude, 5))
        osm_key = (element_type, element_id)
        if osm_key in seen_ids or place_key in seen_places:
            continue
        seen_ids.add(osm_key)
        seen_places.add(place_key)
        clinic: dict[str, Any] = {
            "id": f"{element_type}/{element_id}" if isinstance(element_id, int) else None,
            "name": name,
            "latitude": clinic_latitude,
            "longitude": clinic_longitude,
            "distance_meters": round(distance),
            "address": _address_from_tags(tags),
            "specialty": "Dermatology",
            "phone": _optional_tag(tags, "contact:phone", "phone"),
            "website": _optional_tag(tags, "contact:website", "website"),
            "opening_hours": _optional_tag(tags, "opening_hours"),
            "osm_url": (
                f"https://www.openstreetmap.org/{element_type}/{element_id}"
                if isinstance(element_id, int)
                else None
            ),
        }
        clinics.append(clinic)
    clinics.sort(key=lambda clinic: clinic["distance_meters"])
    return clinics


def _search_overpass(latitude: float, longitude: float) -> list[dict[str, Any]]:
    endpoint = _configured_provider_url("CLINIC_OVERPASS_URL", OVERPASS_DEFAULT_URL)
    try:
        response = httpx.post(
            endpoint,
            data={"data": _overpass_query(latitude, longitude)},
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Clinic search timed out. Retry the search.") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail="Clinic data is temporarily unavailable.") from exc
    if response.status_code == 429:
        raise HTTPException(status_code=503, detail="Clinic data is busy. Retry in a moment.")
    if response.status_code >= 500 or response.status_code < 200:
        raise HTTPException(status_code=502, detail="Clinic data is temporarily unavailable.")
    try:
        body = response.json()
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="Clinic provider returned invalid data.") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=502, detail="Clinic provider returned invalid data.")
    return _normalize_clinics(body.get("elements"), latitude, longitude)


@router.post("/search")
def search_nearby_clinics(payload: ClinicSearchRequest, request: Request) -> dict[str, Any]:
    has_latitude, has_longitude = payload.latitude is not None, payload.longitude is not None
    has_locality = payload.locality is not None
    if has_latitude != has_longitude or has_locality == (has_latitude and has_longitude):
        raise HTTPException(status_code=422, detail="Provide either both coordinates or one locality.")
    if has_latitude:
        latitude, longitude = payload.latitude, payload.longitude
        searched_area = None
        search_kind = "device_location"
    else:
        locality = payload.locality.strip()
        if len(locality) < 2:
            raise HTTPException(status_code=422, detail="Enter a locality, area, PIN code, or city.")
        _check_request_rate(request.client.host if request.client else "unknown")
        latitude, longitude, searched_area = _geocode_locality(locality)
        search_kind = "locality"
    if not _valid_coordinates(latitude, longitude):
        raise HTTPException(status_code=422, detail="Coordinates are invalid.")
    if has_latitude:
        _check_request_rate(request.client.host if request.client else "unknown")
    clinics = _search_overpass(latitude, longitude)
    return {
        "count": len(clinics),
        "radius_meters": MAX_RADIUS_METERS,
        "distance_type": "straight_line_estimate",
        "searched_area": searched_area,
        "search_kind": search_kind,
        "clinics": clinics,
        "provider": "OpenStreetMap contributors",
        "provider_url": "https://www.openstreetmap.org/copyright",
        "coverage_notice": "OpenStreetMap coverage may be incomplete. No live opening status or availability is verified.",
    }