#!/usr/bin/env python3
"""
weather_fetcher.py

Fetch current weather for many cities concurrently via the free
Open-Meteo API (no API key required).

Usage:
    python weather_fetcher.py
    python weather_fetcher.py "Reykjavik" "Cape Town"
    python weather_fetcher.py -c cities.txt -f json
    python weather_fetcher.py -c 10 --verbose

Requirements:
    pip install httpx
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import httpx

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL  = "https://api.open-meteo.com/v1/forecast"
USER_AGENT    = "weather-fetcher/1.0"
DEFAULT_TIMEOUT    = 10.0
DEFAULT_CONCURRENCY = 6
RETRYABLE_STATUS = {502, 503, 504}

DEFAULT_CITIES: tuple[str, ...] = (
    "London", "Tokyo", "New York", "Paris", "Sydney",
    "Berlin", "Mumbai", "Dubai", "São Paulo", "Cairo",
    "Moscow", "Toronto", "Singapore", "Hong Kong", "Rome",
    "Buenos Aires", "Istanbul", "Seoul", "Mexico City", "Lagos",
)

# WMO weather interpretation codes (https://open-meteo.com/en/docs)
WMO_CODES: dict[int, str] = {
    0: "Clear", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    56: "Light freezing drizzle", 57: "Dense freezing drizzle",
    61: "Light rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Light freezing rain", 67: "Heavy freezing rain",
    71: "Light snow", 73: "Moderate snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Light rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    85: "Light snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm w/ light hail", 99: "Thunderstorm w/ heavy hail",
}

logger = logging.getLogger("weather")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass(slots=True, frozen=True)
class Coordinates:
    latitude:  float
    longitude: float
    name:      str
    country:   str | None = None
    admin1:    str | None = None


@dataclass(slots=True)
class WeatherReport:
    city:         str
    country:      str | None
    latitude:     float | None
    longitude:    float | None
    temperature_c: float | None
    feels_like_c: float | None
    humidity_pct: int | None
    wind_kmh:     float | None
    weather_code: int | None
    description:  str
    fetched_at:   str
    error:        str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class WeatherError(Exception):
    """Raised when a weather/geocoding request fails permanently."""


# ---------------------------------------------------------------------------
# Async client
# ---------------------------------------------------------------------------
class WeatherClient:
    """Async wrapper around the Open-Meteo geocoding + forecast APIs."""

    def __init__(
        self,
        *,
        timeout:    float = DEFAULT_TIMEOUT,
        concurrency: int   = DEFAULT_CONCURRENCY,
        max_retries: int   = 3,
    ) -> None:
        self._timeout     = timeout
        self._concurrency = concurrency
        self._max_retries = max_retries
        self._sem         = asyncio.Semaphore(concurrency)
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "WeatherClient":
        self._client = httpx.AsyncClient(
            timeout=self._timeout,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            follow_redirects=True,
        )
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    # ---- public ------------------------------------------------------------
    async def get_report(self, city: str) -> WeatherReport:
        """Resolve *city* and return its current weather. Never raises."""
        async with self._sem:
            ts = _now_iso()
            try:
                coords  = await self._geocode(city)
                payload = await self._forecast(coords)
            except WeatherError as e:
                logger.warning("Failed to fetch %r: %s", city, e)
                return WeatherReport(
                    city=city, country=None, latitude=None, longitude=None,
                    temperature_c=None, feels_like_c=None, humidity_pct=None,
                    wind_kmh=None, weather_code=None, description="N/A",
                    fetched_at=ts, error=str(e),
                )
            return self._build_report(coords, payload, ts)

    # ---- internals ---------------------------------------------------------
    async def _request_json(self, url: str, params: dict) -> dict:
        assert self._client is not None
        last_exc: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                resp = await self._client.get(url, params=params)
                if resp.status_code in RETRYABLE_STATUS and attempt < self._max_retries:
                    await asyncio.sleep(0.4 * attempt)
                    continue
                resp.raise_for_status()
                return resp.json()
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt >= self._max_retries:
                    break
                await asyncio.sleep(0.4 * attempt)
        raise WeatherError(f"{type(last_exc).__name__}: {last_exc}")

    async def _geocode(self, city: str) -> Coordinates:
        data = await self._request_json(
            GEOCODING_URL,
            {"name": city, "count": 1, "language": "en", "format": "json"},
        )
        results = data.get("results") or []
        if not results:
            raise WeatherError(f"no results for {city!r}")
        top = results[0]
        return Coordinates(
            latitude=float(top["latitude"]),
            longitude=float(top["longitude"]),
            name=str(top.get("name") or city),
            country=top.get("country"),
            admin1=top.get("admin1"),
        )

    async def _forecast(self, coords: Coordinates) -> dict:
        return await self._request_json(
            FORECAST_URL,
            {
                "latitude":  coords.latitude,
                "longitude": coords.longitude,
                "current":   "temperature_2m,apparent_temperature,"
                             "relative_humidity_2m,wind_speed_10m,weather_code",
                "wind_speed_unit": "kmh",
                "timezone":  "auto",
            },
        )

    @staticmethod
    def _build_report(coords: Coordinates, payload: dict, ts: str) -> WeatherReport:
        current = payload.get("current") or {}
        code = current.get("weather_code")
        code_int = int(code) if isinstance(code, (int, float)) else None
        return WeatherReport(
            city=coords.name,
            country=coords.country,
            latitude=coords.latitude,
            longitude=coords.longitude,
            temperature_c=_maybe_float(current.get("temperature_2m")),
            feels_like_c=_maybe_float(current.get("apparent_temperature")),
            humidity_pct=_maybe_int(current.get("relative_humidity_2m")),
            wind_kmh=_maybe_float(current.get("wind_speed_10m")),
            weather_code=code_int,
            description=WMO_CODES.get(code_int or -1, "Unknown"),
            fetched_at=ts,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _maybe_float(v) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _maybe_int(v) -> int | None:
    f = _maybe_float(v)
    return int(f) if f is not None else None


async def fetch_all(cities: Iterable[str], concurrency: int) -> list[WeatherReport]:
    async with WeatherClient(concurrency=concurrency) as client:
        return await asyncio.gather(*(client.get_report(c) for c in cities))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def _fmt(v, *, fmt: str = "{:.1f}", na: str = "N/A") -> str:
    if v is None:
        return na
    if isinstance(v, float):
        return fmt.format(v)
    return str(v)


def render_table(reports: Sequence[WeatherReport]) -> str:
    headers = ("City", "Country", "Temp°C", "Feels°C", "Hum%",
               "Wind km/h", "Conditions", "Status")
    rows: list[tuple[str, ...]] = []
    for r in reports:
        rows.append((
            r.city,
            r.country or "-",
            _fmt(r.temperature_c),
            _fmt(r.feels_like_c),
            _fmt(r.humidity_pct, fmt="{}"),
            _fmt(r.wind_kmh),
            r.description if r.ok else "-",
            "OK" if r.ok else f"ERR ({r.error})",
        ))

    widths = [
        max(len(str(row[i])) for row in (headers, *rows))
        for i in range(len(headers))
    ]

    def line(row: tuple[str, ...]) -> str:
        return "  ".join(str(cells).ljust(widths[i]) for i, cells in enumerate(row))

    sep = "  ".join("-" * w for w in widths)
    out = [line(headers), sep]
    out.extend(line(r) for r in rows)
    return "\n".join(out)


def render_json(reports: Sequence[WeatherReport]) -> str:
    return json.dumps([asdict(r) for r in reports], indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def load_cities(args: argparse.Namespace) -> list[str]:
    if args.cities_file:
        text = Path(args.cities_file).read_text(encoding="utf-8")
        cities = [ln.strip() for ln in text.splitlines()
                  if ln.strip() and not ln.startswith("#")]
        if not cities:
            raise SystemExit(f"No cities found in {args.cities_file}")
        return cities
    if args.cities:
        return list(args.cities)
    return list(DEFAULT_CITIES)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="weather_fetcher",
        description="Fetch current weather for one or many cities concurrently.",
    )
    p.add_argument("cities", nargs="*", help="City names (default: built-in list of 20)")
    p.add_argument(
        "-f", "--file", dest="cities_file",
        help="Read city names from a text file (one per line, '#' = comment).",
    )
    p.add_argument(
        "-c", "--concurrency", type=int, default=DEFAULT_CONCURRENCY,
        help=f"Max concurrent requests (default: {DEFAULT_CONCURRENCY}).",
    )
    p.add_argument(
        "--format", choices=("table", "json"), default="table",
        help="Output format (default: table).",
    )
    p.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT,
        help=f"Per-request timeout in seconds (default: {DEFAULT_TIMEOUT}).",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")
    return p


async def run(args: argparse.Namespace) -> int:
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )
    cities = load_cities(args)
    print(f"Fetching weather for {len(cities)} cities "
          f"(concurrency={args.concurrency})...", file=sys.stderr)

    reports = await fetch_all(cities, concurrency=args.concurrency)

    if args.format == "json":
        print(render_json(reports))
    else:
        print(render_table(reports))

    ok  = sum(1 for r in reports if r.ok)
    bad = len(reports) - ok
    print(f"\nSummary: {ok} succeeded, {bad} failed.", file=sys.stderr)
    return 0 if bad == 0 else 1


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
