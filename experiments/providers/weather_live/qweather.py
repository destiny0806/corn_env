from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass
from datetime import date as Date
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import requests


SHANGHAI_TZ = timezone(timedelta(hours=8))
WEATHER_KEYS = (
    "temperature_c",
    "humidity_pct",
    "precipitation_mm",
    "wind_speed_ms",
)


class WeatherProviderError(RuntimeError):
    pass


class WeatherConfigurationError(WeatherProviderError):
    pass


@dataclass(frozen=True)
class QWeatherConfig:
    api_host: str
    api_key: str | None = None
    bearer_token: str | None = None
    geo_host: str = "https://geoapi.qweather.com"
    geo_path: str = "/v2/city/lookup"
    timeout_s: float = 10.0
    language: str = "zh"
    default_latitude: float | None = None
    default_longitude: float | None = None

    @classmethod
    def from_env(cls) -> "QWeatherConfig":
        api_host = _normalize_host(os.getenv("QWEATHER_API_HOST", ""))
        api_key = os.getenv("QWEATHER_API_KEY") or None
        bearer_token = (
            os.getenv("QWEATHER_BEARER_TOKEN")
            or os.getenv("QWEATHER_TOKEN")
            or None
        )
        configured_geo_host = os.getenv("QWEATHER_GEO_HOST", "").strip()
        configured_geo_path = os.getenv("QWEATHER_GEO_PATH", "").strip()
        if configured_geo_host:
            geo_host = _normalize_host(configured_geo_host)
            geo_path = configured_geo_path or (
                "/v2/city/lookup"
                if "geoapi.qweather.com" in geo_host
                else "/geo/v2/city/lookup"
            )
        else:
            geo_host = api_host
            geo_path = configured_geo_path or "/geo/v2/city/lookup"
        timeout_s = _float_or_none(os.getenv("QWEATHER_TIMEOUT_S")) or 10.0
        language = os.getenv("QWEATHER_LANGUAGE", "zh")
        latitude = _float_or_none(os.getenv("QWEATHER_DEFAULT_LAT"))
        longitude = _float_or_none(os.getenv("QWEATHER_DEFAULT_LON"))
        if not api_host:
            raise WeatherConfigurationError(
                "缺少 QWEATHER_API_HOST；应填写控制台分配的 API Host。"
            )
        if not api_key and not bearer_token:
            raise WeatherConfigurationError(
                "缺少鉴权配置：设置 QWEATHER_API_KEY，或设置 "
                "QWEATHER_BEARER_TOKEN。"
            )
        if (latitude is None) != (longitude is None):
            raise WeatherConfigurationError(
                "QWEATHER_DEFAULT_LAT 与 QWEATHER_DEFAULT_LON 必须同时设置。"
            )
        return cls(
            api_host=api_host,
            api_key=api_key,
            bearer_token=bearer_token,
            geo_host=geo_host,
            geo_path=geo_path,
            timeout_s=timeout_s,
            language=language,
            default_latitude=latitude,
            default_longitude=longitude,
        )

    def request_headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["X-QW-Api-Key"] = self.api_key
        elif self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        else:
            raise WeatherConfigurationError("和风天气鉴权信息为空。")
        return headers


@dataclass(frozen=True)
class Location:
    latitude: float
    longitude: float
    name: str | None = None
    admin1: str | None = None
    admin2: str | None = None


HttpGetJson = Callable[
    [str, Mapping[str, Any], Mapping[str, str], float],
    Mapping[str, Any],
]


class QWeatherProvider:
    def __init__(
        self,
        config: QWeatherConfig,
        http_get_json: HttpGetJson | None = None,
        before_request: Callable[[], None] | None = None,
    ) -> None:
        self.config = config
        self._http_get_json = http_get_json or _requests_get_json
        self._before_request = before_request
        self._location_cache: dict[str, Location] = {}

    def get(self, region: str | None, date: str | None = None) -> dict[str, Any]:
        location = self.resolve_location(region)
        requested_date = parse_date_or_today(date)
        today = today_shanghai()
        if requested_date == today:
            return self.get_current(location=location)
        if today < requested_date <= today + timedelta(days=7):
            forecast = self.get_forecast(location=location, days=7)
            row = next(
                (
                    item
                    for item in forecast["days"]
                    if item["date"] == requested_date.isoformat()
                ),
                None,
            )
            if row is None:
                raise WeatherProviderError(
                    f"和风天气预报中没有 {requested_date.isoformat()} 的数据。"
                )
            return _forecast_row_to_weather_result(row)
        raise WeatherProviderError(
            "和风天气在线接口不提供历史日期数据；历史实验请使用快照 provider。"
        )

    def get_current(
        self,
        region: str | None = None,
        location: Location | None = None,
    ) -> dict[str, Any]:
        location = location or self.resolve_location(region)
        requested_at = datetime.now(SHANGHAI_TZ).isoformat(timespec="seconds")
        payload = self._request_json(
            _join_url(
                self.config.api_host,
                f"/weather/v1/current/{location.latitude:.6f}/{location.longitude:.6f}",
            ),
            {"localTime": "true", "lang": self.config.language},
        )
        return normalize_current(payload, requested_at=requested_at)

    def get_forecast(
        self,
        region: str | None = None,
        days: int = 3,
        location: Location | None = None,
    ) -> dict[str, Any]:
        if not 1 <= days <= 7:
            raise ValueError("days 必须在 1 到 7 之间。")
        location = location or self.resolve_location(region)
        payload = self._request_json(
            _join_url(
                self.config.api_host,
                f"/weather/v1/daily/{location.latitude:.6f}/{location.longitude:.6f}",
            ),
            {
                "days": str(days),
                "localTime": "true",
                "lang": self.config.language,
            },
        )
        rows = normalize_daily(payload)
        if len(rows) > days:
            rows = rows[:days]
        return {
            "source": "qweather:daily",
            "generated_at": datetime.now(SHANGHAI_TZ).isoformat(timespec="seconds"),
            "location": {
                "latitude": location.latitude,
                "longitude": location.longitude,
                "name": location.name,
                "admin1": location.admin1,
                "admin2": location.admin2,
            },
            "days": rows,
            "metadata": _extract_metadata(payload),
            "missing": [] if rows else ["all"],
        }

    def resolve_location(self, region: str | None) -> Location:
        if region:
            coordinate = parse_coordinates(region)
            if coordinate is not None:
                return coordinate
            cached = self._location_cache.get(region)
            if cached is not None:
                return cached
            location = self._lookup_location(region)
            self._location_cache[region] = location
            return location
        if self.config.default_latitude is not None:
            return Location(
                latitude=self.config.default_latitude,
                longitude=self.config.default_longitude,
                name=None,
            )
        raise WeatherConfigurationError(
            "缺少 region/lat/lon；设置 QWEATHER_DEFAULT_LAT/LON 或传入地区名。"
        )

    def _lookup_location(self, region: str) -> Location:
        payload = self._request_json(
            _join_url(self.config.geo_host, self.config.geo_path),
            {
                "location": region,
                "number": "10",
                "lang": self.config.language,
            },
        )
        rows = payload.get("location")
        if not isinstance(rows, list) or not rows:
            raise WeatherProviderError(f"和风天气无法解析地区：{region}")
        row = _select_location_row(region, rows)
        latitude = _float_or_none(row.get("lat"))
        longitude = _float_or_none(row.get("lon"))
        if latitude is None or longitude is None:
            raise WeatherProviderError(f"地区缺少经纬度：{region}")
        return Location(
            latitude=latitude,
            longitude=longitude,
            name=_string_or_none(row.get("name")),
            admin1=_string_or_none(row.get("adm1")),
            admin2=_string_or_none(row.get("adm2")),
        )

    def _request_json(
        self,
        url: str,
        params: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        if self._before_request is not None:
            self._before_request()
        try:
            payload = self._http_get_json(
                url,
                params,
                self.config.request_headers(),
                self.config.timeout_s,
            )
        except requests.RequestException as exc:
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None)
            detail = ""
            if response is not None:
                try:
                    error_payload = response.json()
                    error = error_payload.get("error", {})
                    if isinstance(error, Mapping):
                        detail = _string_or_none(error.get("detail")) or ""
                    if not detail:
                        detail = _string_or_none(error_payload.get("code")) or ""
                except ValueError:
                    detail = ""
            suffix = f"HTTP {status}" if status is not None else exc.__class__.__name__
            if detail:
                suffix += f"：{detail[:200]}"
            raise WeatherProviderError(f"和风天气请求失败：{suffix}") from exc
        except ValueError as exc:
            raise WeatherProviderError("和风天气返回了非 JSON 响应。") from exc
        if not isinstance(payload, Mapping):
            raise WeatherProviderError("和风天气响应不是 JSON 对象。")
        code = str(payload.get("code", "")).strip()
        if code and code != "200":
            raise WeatherProviderError(
                f"和风天气返回错误码 {code}：{_qweather_error_hint(code)}"
            )
        return payload


class SnapshotWeatherProvider:
    def __init__(self, root: str | Path, max_day_shift: int = 3) -> None:
        self.root = Path(root)
        self.max_day_shift = max_day_shift

    def get(self, region: str | None, date: str | None = None) -> dict[str, Any]:
        requested_date = parse_date_or_today(date)
        if not self.root.is_dir():
            return empty_weather_result(["snapshot:root_missing"])
        candidates: list[tuple[int, Path, Mapping[str, Any]]] = []
        for path in sorted(self.root.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(payload, Mapping):
                continue
            snapshot_region = _string_or_none(payload.get("region"))
            if region and snapshot_region and not _regions_match(region, snapshot_region):
                continue
            observation_date = _snapshot_date(payload, path)
            if observation_date is None:
                continue
            shift = abs((observation_date - requested_date).days)
            if shift <= self.max_day_shift:
                candidates.append((shift, path, payload))
        if not candidates:
            return empty_weather_result(["all"])
        shift, path, payload = min(candidates, key=lambda item: item[0])
        result = _normalize_snapshot(payload)
        snapshot_date = _snapshot_date(payload, path)
        if shift and snapshot_date is not None:
            sign = "+" if snapshot_date > requested_date else "-"
            result["missing"].append(f"date_shift:{sign}{shift}d")
        return result


class CompositeWeatherProvider:
    def __init__(
        self,
        primary: QWeatherProvider,
        fallback: SnapshotWeatherProvider,
    ) -> None:
        self.primary = primary
        self.fallback = fallback

    def get(self, region: str | None, date: str | None = None) -> dict[str, Any]:
        try:
            return self.primary.get(region, date)
        except Exception as exc:
            result = self.fallback.get(region, date)
            result["missing"].append(f"fallback:{exc.__class__.__name__}")
            return result

    def get_forecast(
        self,
        region: str | None = None,
        days: int = 3,
        location: Location | None = None,
    ) -> dict[str, Any]:
        return self.primary.get_forecast(region=region, days=days, location=location)


def normalize_current(
    payload: Mapping[str, Any],
    requested_at: str | None = None,
) -> dict[str, Any]:
    source = _first_mapping(payload, ("now", "current", "weather", "data"))
    if source is None:
        source = payload
    missing: list[str] = []

    temperature = _extract_number(
        source,
        ("temp", "temperature", "temperature_c", "temp_c"),
    )
    humidity = _extract_humidity(
        source,
        ("humidity", "relativeHumidity", "relative_humidity", "humidity_pct"),
    )
    precipitation = _extract_precipitation(
        source,
        ("precip", "precipitation", "precipitationAmount", "precipitation_mm"),
    )
    wind_speed = _extract_wind_speed(
        source,
        ("windSpeed", "wind_speed", "wind", "wind_speed_ms"),
    )

    values = {
        "temperature_c": temperature,
        "humidity_pct": humidity,
        "precipitation_mm": precipitation,
        "wind_speed_ms": wind_speed,
    }
    for key, value in values.items():
        if value is None:
            missing.append(key)

    observation_time = _extract_observation_time(payload, source)
    if observation_time is None:
        update_time = _string_or_none(payload.get("updateTime"))
        if update_time:
            observation_time = update_time
            missing.append("observation_time:from_update_time")
        else:
            observation_time = requested_at or datetime.now(SHANGHAI_TZ).isoformat(
                timespec="seconds"
            )
            missing.append("observation_time:request_time")

    return {
        "source": "qweather:current",
        "observation_time": observation_time,
        "values": values,
        "metadata": _extract_metadata(payload),
        "missing": missing,
    }

def normalize_daily(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = _first_sequence(payload, ("daily", "days", "forecast", "forecasts"))
    if rows is None:
        return []
    normalized: list[dict[str, Any]] = []
    for row in rows:
        if isinstance(row, Mapping):
            normalized.append(_normalize_daily_row(row))
    return [row for row in normalized if row["date"]]


def _normalize_daily_row(row: Mapping[str, Any]) -> dict[str, Any]:
    missing: list[str] = []
    day_date = _daily_date(row)
    day_part = _first_mapping(row, ("daytime", "day"))
    night_part = _first_mapping(row, ("nighttime", "night"))

    temp_max = _extract_number(
        row,
        ("tempMax", "temperatureMax", "temperature_max_c"),
    )
    temp_min = _extract_number(
        row,
        ("tempMin", "temperatureMin", "temperature_min_c"),
    )
    temp_avg = _extract_number(
        row,
        ("temperatureAvg", "temperature_avg_c"),
    )
    temperature = _first_mapping(row, ("temperature", "temp"))
    if temperature is not None:
        temp_max = (
            temp_max
            if temp_max is not None
            else _extract_nested_number(temperature, ("max", "maximum", "high"))
        )
        temp_min = (
            temp_min
            if temp_min is not None
            else _extract_nested_number(temperature, ("min", "minimum", "low"))
        )
    if temp_avg is None:
        temp_avg = _mean_defined((temp_max, temp_min))

    humidity = _extract_humidity(
        row,
        ("humidity", "relativeHumidity", "humidity_pct"),
    )
    if humidity is None:
        humidity_mapping = _first_mapping(row, ("humidity", "relativeHumidity"))
        if humidity_mapping is not None:
            day_humidity = _extract_nested_number(
                humidity_mapping, ("day", "daytime", "max")
            )
            night_humidity = _extract_nested_number(
                humidity_mapping, ("night", "nighttime", "min")
            )
            humidity = _humidity_pct(
                _mean_defined((day_humidity, night_humidity))
            )
    if humidity is None:
        humidity = _humidity_pct(
            _mean_defined(
                (
                    _extract_humidity(day_part or {}, ("humidity",)),
                    _extract_humidity(night_part or {}, ("humidity",)),
                )
            )
        )

    precipitation = _extract_precipitation(
        row,
        ("precip", "precipitation", "precipitation_mm"),
    )
    precipitation_probability = _extract_precipitation_probability(
        row, ("precipProbability", "precipitationProbability")
    )
    precipitation_mapping = _first_mapping(row, ("precipitation",))
    if precipitation_mapping is not None:
        if precipitation is None:
            precipitation = _extract_nested_number(
                precipitation_mapping, ("amount", "total", "value")
            )
        if precipitation_probability is None:
            precipitation_probability = _probability_pct(
                _extract_nested_number(
                    precipitation_mapping, ("probability", "chance")
                )
            )
    if precipitation is None:
        precipitation = _sum_defined(
            (
                _extract_precipitation(day_part or {}, ("precipitation",)),
                _extract_precipitation(night_part or {}, ("precipitation",)),
            )
        )
    if precipitation_probability is None:
        precipitation_probability = _max_defined(
            (
                _extract_precipitation_probability(
                    day_part or {}, ("precipitationProbability",)
                ),
                _extract_precipitation_probability(
                    night_part or {}, ("precipitationProbability",)
                ),
                _probability_pct(
                    _extract_nested_number(
                        _first_mapping(day_part or {}, ("precipitation",)) or {},
                        ("probability",),
                    )
                ),
                _probability_pct(
                    _extract_nested_number(
                        _first_mapping(night_part or {}, ("precipitation",)) or {},
                        ("probability",),
                    )
                ),
            )
        )

    wind_speed = _extract_daily_wind_speed(row)
    day_wind = _extract_wind_speed(day_part or {}, ("wind", "windSpeed"))
    night_wind = _extract_wind_speed(night_part or {}, ("wind", "windSpeed"))
    if wind_speed is None:
        wind_speed = _mean_defined((day_wind, night_wind))
    wind_speed_max = _max_defined((wind_speed, day_wind, night_wind))

    condition_day = _condition_text(day_part)
    condition_night = _condition_text(night_part)
    values = {
        "temperature_max_c": temp_max,
        "temperature_min_c": temp_min,
        "temperature_avg_c": temp_avg,
        "humidity_pct": humidity,
        "precipitation_mm": precipitation,
        "precipitation_probability_pct": precipitation_probability,
        "wind_speed_ms": wind_speed,
        "wind_speed_max_ms": wind_speed_max,
        "condition_day": condition_day,
        "condition_night": condition_night,
    }
    for key, value in values.items():
        if value is None:
            missing.append(key)
    return {
        "date": day_date,
        **values,
        "missing": missing,
    }

def _forecast_row_to_weather_result(row: Mapping[str, Any]) -> dict[str, Any]:
    temp_max = _float_or_none(row.get("temperature_max_c"))
    temp_min = _float_or_none(row.get("temperature_min_c"))
    temperature = _float_or_none(row.get("temperature_avg_c"))
    derived_temperature = temperature is None
    if temperature is None:
        temperature = _mean_defined((temp_max, temp_min))
    values = {
        "temperature_c": temperature,
        "humidity_pct": _float_or_none(row.get("humidity_pct")),
        "precipitation_mm": _float_or_none(row.get("precipitation_mm")),
        "wind_speed_ms": _float_or_none(row.get("wind_speed_ms")),
        "condition_day": row.get("condition_day"),
        "condition_night": row.get("condition_night"),
    }
    missing = [key for key, value in values.items() if value is None]
    if temperature is not None and derived_temperature:
        missing.append("temperature:forecast_daily_mean")
    missing.extend(str(item) for item in row.get("missing", []) if item)
    return {
        "source": "qweather:daily:forecast",
        "observation_time": (
            f"{row.get('date')}T12:00:00+08:00" if row.get("date") else None
        ),
        "values": values,
        "missing": sorted(set(missing)),
    }

def empty_weather_result(missing: Sequence[str]) -> dict[str, Any]:
    return {
        "source": "snapshot",
        "observation_time": None,
        "values": {key: None for key in WEATHER_KEYS},
        "missing": list(missing),
    }


def parse_coordinates(value: str) -> Location | None:
    match = re.fullmatch(
        r"\s*(-?\d+(?:\.\d+)?)\s*[,，]\s*(-?\d+(?:\.\d+)?)\s*",
        value,
    )
    if not match:
        return None
    latitude = float(match.group(1))
    longitude = float(match.group(2))
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise WeatherProviderError(f"坐标超出范围：{value}")
    return Location(latitude=latitude, longitude=longitude)


def parse_date_or_today(value: str | None) -> Date:
    if not value:
        return today_shanghai()
    try:
        return Date.fromisoformat(value)
    except ValueError as exc:
        raise WeatherProviderError(
            f"日期格式错误：{value}，应为 YYYY-MM-DD。"
        ) from exc


def today_shanghai() -> Date:
    return datetime.now(SHANGHAI_TZ).date()


def _requests_get_json(
    url: str,
    params: Mapping[str, Any],
    headers: Mapping[str, str],
    timeout_s: float,
) -> Mapping[str, Any]:
    response = requests.get(url, params=params, headers=headers, timeout=timeout_s)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, Mapping):
        raise ValueError("响应不是 JSON 对象")
    return payload


def _normalize_snapshot(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw_values = payload.get("values")
    values = (
        dict(raw_values)
        if isinstance(raw_values, Mapping)
        else {key: payload.get(key) for key in WEATHER_KEYS}
    )
    normalized_values = {
        key: _float_or_none(values.get(key)) for key in WEATHER_KEYS
    }
    missing = [
        str(item) for item in payload.get("missing", []) if item is not None
    ]
    missing.extend(
        key for key, value in normalized_values.items() if value is None
    )
    return {
        "source": _string_or_none(payload.get("source")) or "snapshot",
        "observation_time": _string_or_none(payload.get("observation_time")),
        "values": normalized_values,
        "missing": sorted(set(missing)),
    }


def _snapshot_date(payload: Mapping[str, Any], path: Path) -> Date | None:
    observation_time = _string_or_none(payload.get("observation_time"))
    if observation_time:
        try:
            return Date.fromisoformat(observation_time[:10])
        except ValueError:
            pass
    match = re.search(r"(\d{4}-\d{2}-\d{2})", path.stem)
    if not match:
        return None
    try:
        return Date.fromisoformat(match.group(1))
    except ValueError:
        return None


def _regions_match(requested: str, snapshot: str) -> bool:
    left = re.sub(r"[省市自治区特别行政区]", "", requested)
    right = re.sub(r"[省市自治区特别行政区]", "", snapshot)
    return left == right or left in right or right in left


def _extract_number(source: Mapping[str, Any], keys: Iterable[str]) -> float | None:
    for key in keys:
        if key not in source:
            continue
        value = _number_from_value(source[key])
        if value is not None:
            return value
    return None


def _extract_nested_number(
    source: Mapping[str, Any],
    keys: Iterable[str],
) -> float | None:
    return _extract_number(source, keys)


def _extract_humidity(
    source: Mapping[str, Any],
    keys: Iterable[str],
) -> float | None:
    return _humidity_pct(_extract_number(source, keys))


def _humidity_pct(value: float | None) -> float | None:
    if value is None:
        return None
    if 0 <= value <= 1:
        return round(value * 100.0, 4)
    return value


def _extract_precipitation(
    source: Mapping[str, Any],
    keys: Iterable[str],
) -> float | None:
    for key in keys:
        if key not in source:
            continue
        raw = source[key]
        if isinstance(raw, Mapping):
            value = _extract_nested_number(raw, ("amount", "total", "value"))
        else:
            value = _number_from_value(raw)
        if value is not None:
            return value
    return None


def _extract_precipitation_probability(
    source: Mapping[str, Any],
    keys: Iterable[str],
) -> float | None:
    return _probability_pct(_extract_number(source, keys))


def _probability_pct(value: float | None) -> float | None:
    if value is None:
        return None
    if 0 <= value <= 1:
        return round(value * 100.0, 4)
    return value


def _extract_wind_speed(
    source: Mapping[str, Any],
    keys: Iterable[str],
) -> float | None:
    for key in keys:
        if key not in source:
            continue
        raw = source[key]
        if isinstance(raw, Mapping):
            speed = raw.get("speed")
            unit = _string_or_none(raw.get("unit"))
            if isinstance(speed, Mapping):
                unit = _string_or_none(speed.get("unit")) or unit
                value = _number_from_value(speed.get("value"))
            else:
                value = _number_from_value(speed)
            if value is not None:
                return _speed_to_ms(value, unit)
        else:
            value = _number_from_value(raw)
            if value is not None:
                legacy_kmh = key.startswith("windSpeed")
                return _speed_to_ms(value, "km/h" if legacy_kmh else None)
    return None


def _extract_daily_wind_speed(row: Mapping[str, Any]) -> float | None:
    direct = _extract_wind_speed(
        row,
        ("windSpeed", "wind_speed", "wind", "wind_speed_ms"),
    )
    if direct is not None:
        return direct
    day_speed = _extract_wind_speed(
        row,
        ("windSpeedDay", "wind_speed_day"),
    )
    night_speed = _extract_wind_speed(
        row,
        ("windSpeedNight", "wind_speed_night"),
    )
    return _mean_defined((day_speed, night_speed))


def _select_location_row(
    requested_region: str,
    rows: Sequence[Any],
) -> Mapping[str, Any]:
    mappings = [row for row in rows if isinstance(row, Mapping)]
    if not mappings:
        raise WeatherProviderError(f"和风天气无法解析地区：{requested_region}")
    requested = _normalized_region(requested_region)
    exact = [
        row
        for row in mappings
        if _normalized_region(_string_or_none(row.get("name")) or "")
        == requested
    ]
    province_matches = [
        row
        for row in mappings
        if _normalized_region(_string_or_none(row.get("adm1")) or "")
        == requested
    ]
    if len(province_matches) >= 2:
        centers = [
            row
            for row in province_matches
            if _normalized_region(_string_or_none(row.get("name")) or "")
            == _normalized_region(_string_or_none(row.get("adm2")) or "")
        ]
        return centers[0] if centers else province_matches[0]
    if exact:
        return exact[0]
    return mappings[0]


def _normalized_region(value: str) -> str:
    return re.sub(
        r"(特别行政区|维吾尔自治区|壮族自治区|回族自治区|自治区|省|市|地区|盟|州)$",
        "",
        value.strip(),
    )


def _daily_date(row: Mapping[str, Any]) -> str | None:
    value = _first_string(
        row,
        ("date", "fxDate", "forecastDate", "forecastStartTime"),
    )
    return value[:10] if value else None


def _condition_text(part: Mapping[str, Any] | None) -> str | None:
    if not part:
        return None
    condition = _first_mapping(part, ("condition",))
    if condition is None:
        return None
    return _first_string(condition, ("text", "name"))


def _extract_metadata(payload: Mapping[str, Any]) -> dict[str, Any]:
    metadata = payload.get("metadata")
    if not isinstance(metadata, Mapping):
        return {}
    result: dict[str, Any] = {}
    tag = _string_or_none(metadata.get("tag"))
    if tag:
        result["tag"] = tag
    attributions = metadata.get("attributions")
    if isinstance(attributions, list):
        result["attributions"] = [
            str(item) for item in attributions if item is not None
        ]
    return result


def _extract_observation_time(
    payload: Mapping[str, Any],
    source: Mapping[str, Any],
) -> str | None:
    for mapping in (source, payload):
        value = _first_string(
            mapping,
            ("obsTime", "observationTime", "observation_time", "time"),
        )
        if value:
            return value
    return None


def _number_from_value(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        match = re.search(r"-?\d+(?:\.\d+)?", value)
        if not match:
            return None
        number = float(match.group(0))
        return number if math.isfinite(number) else None
    if isinstance(value, Mapping):
        for key in ("value", "amount", "speed", "max", "min", "average", "avg"):
            if key in value:
                number = _number_from_value(value[key])
                if number is not None:
                    return number
    return None


def _speed_to_ms(value: float, unit: str | None) -> float:
    normalized_unit = (unit or "").lower().replace(" ", "")
    if normalized_unit in {"km/h", "kmh", "kph"}:
        return round(value / 3.6, 6)
    if normalized_unit == "mph":
        return round(value * 0.44704, 6)
    if normalized_unit in {"knot", "knots", "kt"}:
        return round(value * 0.514444, 6)
    return value


def _first_mapping(
    payload: Mapping[str, Any],
    keys: Iterable[str],
) -> Mapping[str, Any] | None:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, Mapping):
            return value
    return None


def _first_sequence(
    payload: Mapping[str, Any],
    keys: Iterable[str],
) -> Sequence[Any] | None:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, list):
            return value
    data = payload.get("data")
    if isinstance(data, Mapping):
        return _first_sequence(data, keys)
    return None


def _first_string(
    mapping: Mapping[str, Any],
    keys: Iterable[str],
) -> str | None:
    for key in keys:
        value = _string_or_none(mapping.get(key))
        if value:
            return value
    return None


def _string_or_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _float_or_none(value: Any) -> float | None:
    return _number_from_value(value)


def _max_defined(values: Iterable[float | None]) -> float | None:
    numbers = [value for value in values if value is not None]
    if not numbers:
        return None
    return max(numbers)


def _sum_defined(values: Iterable[float | None]) -> float | None:
    numbers = [value for value in values if value is not None]
    if not numbers:
        return None
    return round(sum(numbers), 6)


def _mean_defined(values: Iterable[float | None]) -> float | None:
    numbers = [value for value in values if value is not None]
    if not numbers:
        return None
    return round(sum(numbers) / len(numbers), 6)


def _join_url(host: str, path: str) -> str:
    return f"{host.rstrip('/')}/{path.lstrip('/')}"


def _normalize_host(value: str) -> str:
    host = value.strip().rstrip("/")
    if host and not re.match(r"^https?://", host):
        host = f"https://{host}"
    return host


def _qweather_error_hint(code: str) -> str:
    hints = {
        "400": "请求参数错误",
        "401": "鉴权失败，请检查 API Key/JWT 与 API Host",
        "402": "超过账号余额或调用额度",
        "403": "无访问权限，请检查订阅与 API Host",
        "404": "请求资源不存在",
        "429": "请求过于频繁",
        "500": "和风天气服务端错误",
    }
    return hints.get(code, "未知错误")
