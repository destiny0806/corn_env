from __future__ import annotations

import fcntl
import hashlib
import json
import os
import threading
import time
from datetime import date as Date
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Mapping

from experiments.providers.weather_live import (
    CompositeWeatherProvider,
    QWeatherConfig,
    QWeatherProvider,
    SnapshotWeatherProvider,
    WeatherProviderError,
)
from experiments.providers.weather_live.qweather import SHANGHAI_TZ, today_shanghai


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MONTHLY_LIMIT = 45000
DEFAULT_CURRENT_TTL_S = 900
DEFAULT_FORECAST_TTL_S = 3 * 3600
DEFAULT_REPLAY_SCENARIO = (
    ROOT
    / "experiments"
    / "providers"
    / "weather_snapshot"
    / "yuanyang_2026-07-28_replay.json"
)
DEFAULT_DISPLAY_REPLAY_SCENARIO = (
    ROOT
    / "experiments"
    / "providers"
    / "weather_snapshot"
    / "beijing_2026-07-28_replay.json"
)


class WeatherUsageLedger:
    def __init__(self, path: str | Path, monthly_limit: int) -> None:
        self.path = Path(path)
        self.monthly_limit = max(1, int(monthly_limit))
        self._thread_lock = threading.Lock()

    def consume(self) -> None:
        with self._thread_lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.path.with_suffix(self.path.suffix + ".lock")
            with lock_path.open("a+", encoding="utf-8") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    data = self._load()
                    month = datetime.now(SHANGHAI_TZ).strftime("%Y-%m")
                    if data.get("month") != month:
                        data = {"month": month, "count": 0}
                    count = int(data.get("count") or 0)
                    if count >= self.monthly_limit:
                        raise WeatherProviderError(
                            f"天气 API 月调用达到硬上限 {self.monthly_limit}，"
                            "已停止在线调用。"
                        )
                    data["count"] = count + 1
                    data["updated_at"] = datetime.now(SHANGHAI_TZ).isoformat(
                        timespec="seconds"
                    )
                    self._write(data)
                finally:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def status(self) -> dict[str, Any]:
        return self._load()

    def _load(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"month": datetime.now(SHANGHAI_TZ).strftime("%Y-%m"), "count": 0}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"month": datetime.now(SHANGHAI_TZ).strftime("%Y-%m"), "count": 0}
        return data if isinstance(data, dict) else {}

    def _write(self, data: Mapping[str, Any]) -> None:
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, self.path)


class WeatherContextService:
    def __init__(
        self,
        provider: Any,
        *,
        cache_dir: str | Path = ROOT / "cache" / "weather_context",
        current_ttl_s: int = DEFAULT_CURRENT_TTL_S,
        forecast_ttl_s: int = DEFAULT_FORECAST_TTL_S,
    ) -> None:
        self.provider = provider
        self.cache_dir = Path(cache_dir)
        self.current_ttl_s = max(1, int(current_ttl_s))
        self.forecast_ttl_s = max(1, int(forecast_ttl_s))

    def resolve(self, request: Mapping[str, Any]) -> dict[str, Any] | None:
        if not request or not bool(request.get("needed")):
            return None
        location = str(request.get("location") or "").strip()
        if not location:
            return {
                "status": "missing_location",
                "request": dict(request),
                "source": "weather",
                "values": {},
                "missing": ["location"],
                "summary_text": "问题需要实时天气，但没有提供具体地区。",
            }

        requested_date = _parse_date(request.get("date")) or today_shanghai()
        forecast_days = _bounded_days(request.get("forecast_days"))
        cache_key = _cache_key(location, requested_date, forecast_days)
        cached = self._load_cache(cache_key, forecast_days)
        if cached is not None:
            cached["status"] = "cached"
            return cached

        payload = self._fetch(request, location, requested_date, forecast_days)
        payload["status"] = "ok"
        self._write_cache(cache_key, payload)
        return payload

    def _fetch(
        self,
        request: Mapping[str, Any],
        location: str,
        requested_date: Date,
        forecast_days: int,
    ) -> dict[str, Any]:
        today = today_shanghai()
        current = None
        forecast = None
        if requested_date <= today:
            current = self.provider.get(location, requested_date.isoformat())
        if requested_date > today:
            needed_days = max(
                forecast_days,
                (requested_date - today).days + 1,
                1,
            )
            forecast = self.provider.get_forecast(
                location,
                days=min(7, needed_days),
            )
        elif requested_date == today and forecast_days > 0:
            forecast = self.provider.get_forecast(
                location,
                days=min(7, forecast_days),
            )

        selected_day = None
        if forecast and requested_date > today:
            selected_day = next(
                (
                    row
                    for row in forecast.get("days", [])
                    if row.get("date") == requested_date.isoformat()
                ),
                None,
            )
            if selected_day is None:
                raise WeatherProviderError(
                    f"天气预报中没有 {requested_date.isoformat()} 的数据。"
                )

        values = dict((current or {}).get("values") or {})
        if selected_day:
            values = {
                "temperature_c": selected_day.get("temperature_avg_c"),
                "humidity_pct": selected_day.get("humidity_pct"),
                "precipitation_mm": selected_day.get("precipitation_mm"),
                "wind_speed_ms": selected_day.get("wind_speed_ms"),
            }
        observation_time = (
            (current or {}).get("observation_time")
            or (
                f"{requested_date.isoformat()}T12:00:00+08:00"
                if selected_day
                else None
            )
        )
        missing = list((current or {}).get("missing") or [])
        missing.extend((forecast or {}).get("missing") or [])
        context = {
            "request": dict(request),
            "source": (current or {}).get("source")
            or (forecast or {}).get("source")
            or "weather",
            "observation_time": observation_time,
            "values": values,
            "current": current,
            "forecast": forecast,
            "location": (forecast or {}).get("location")
            or {"name": location},
            "metadata": (current or {}).get("metadata")
            or (forecast or {}).get("metadata")
            or {},
            "missing": sorted(set(str(item) for item in missing if item)),
        }
        context["summary_text"] = _summary_text(context)
        return context

    def _load_cache(self, key: str, forecast_days: int) -> dict[str, Any] | None:
        path = self.cache_dir / f"{key}.json"
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        cached_at = float(data.get("cached_at") or 0)
        ttl = self.forecast_ttl_s if forecast_days > 0 else self.current_ttl_s
        if time.time() - cached_at > ttl:
            return None
        payload = data.get("payload")
        return payload if isinstance(payload, dict) else None

    def _write_cache(self, key: str, payload: Mapping[str, Any]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.cache_dir / f"{key}.json"
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(
                {"cached_at": time.time(), "payload": payload},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        os.replace(temporary, path)


class HistoricalReplayWeatherService:
    """Deterministic, read-only weather source for a recorded demo scenario."""

    def __init__(
        self,
        scenario_path: str | Path = DEFAULT_REPLAY_SCENARIO,
        *,
        default_location: str | None = None,
    ) -> None:
        self.scenario_path = Path(scenario_path)
        payload = json.loads(self.scenario_path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise WeatherProviderError("历史天气场景文件必须是 JSON 对象。")
        self.payload = dict(payload)
        self.scenario_date = _parse_date(payload.get("scenario_date"))
        if self.scenario_date is None:
            raise WeatherProviderError("历史天气场景缺少有效的 scenario_date。")
        raw_days = payload.get("days")
        if not isinstance(raw_days, list) or not raw_days:
            raise WeatherProviderError("历史天气场景缺少 days。")
        self.days: list[dict[str, Any]] = []
        for raw in raw_days:
            if not isinstance(raw, Mapping):
                continue
            day_date = _parse_date(raw.get("date"))
            if day_date is None:
                continue
            row = dict(raw)
            row["date"] = day_date.isoformat()
            self.days.append(row)
        self.days.sort(key=lambda row: str(row["date"]))
        self.days_by_date = {str(row["date"]): row for row in self.days}
        if self.scenario_date.isoformat() not in self.days_by_date:
            raise WeatherProviderError("历史天气场景缺少 scenario_date 当日数据。")
        location = payload.get("location")
        self.location = dict(location) if isinstance(location, Mapping) else {}
        self.default_location = (
            default_location
            or _string_or_none(self.location.get("name"))
            or "河南省新乡市原阳县"
        )

    def resolve(self, request: Mapping[str, Any]) -> dict[str, Any] | None:
        if not request or not bool(request.get("needed")):
            return None
        location = str(request.get("location") or self.default_location).strip()
        if not location:
            return {
                "status": "missing_location",
                "request": dict(request),
                "source": "weather:historical_replay",
                "values": {},
                "missing": ["location"],
                "summary_text": "问题需要天气信息，但没有提供具体地区。",
            }

        requested_date = _parse_date(request.get("date")) or self.scenario_date
        current_day = self.days_by_date.get(
            requested_date.isoformat(),
            self.days_by_date[self.scenario_date.isoformat()],
        )
        anchor_date = Date.fromisoformat(str(current_day["date"]))
        forecast_days = _bounded_days(request.get("forecast_days"))
        future_rows = [
            row
            for row in self.days
            if anchor_date < Date.fromisoformat(str(row["date"]))
        ][:forecast_days]
        values = _replay_day_values(current_day)
        forecast = {
            "source": self.payload.get("source") or "historical_replay",
            "generated_at": self.payload.get("retrieved_at"),
            "location": dict(self.location) or {"name": location},
            "days": [_replay_forecast_day(row) for row in future_rows],
            "metadata": {
                "mode": "historical_replay",
                "scenario_date": self.scenario_date.isoformat(),
                "temporal_resolution": self.payload.get("temporal_resolution"),
                "note": self.payload.get("note"),
            },
            "missing": [],
        }
        context = {
            "status": "ok",
            "request": {
                **dict(request),
                "location": location,
                "date": anchor_date.isoformat(),
                "forecast_days": forecast_days,
            },
            "source": self.payload.get("source") or "weather",
            "observation_time": str(current_day["date"]),
            "values": values,
            "current": {
                "source": self.payload.get("source") or "historical_replay",
                "observation_time": str(current_day["date"]),
                "values": dict(values),
                "missing": [],
            },
            "forecast": forecast,
            "location": dict(self.location) or {"name": location},
            "metadata": {
                "mode": "historical_replay",
                "scenario_date": self.scenario_date.isoformat(),
                "source_url": self.payload.get("source_url"),
                "license": self.payload.get("license"),
                "temporal_resolution": self.payload.get("temporal_resolution"),
                "note": self.payload.get("note"),
            },
            "missing": [
                key for key, value in values.items() if value is None
            ],
        }
        context["summary_text"] = _replay_summary_text(context)
        return context


class LocationAwareReplayWeatherService(HistoricalReplayWeatherService):
    """Select a replay snapshot by the location named in the request."""

    def __init__(
        self,
        scenario_path: str | Path = DEFAULT_REPLAY_SCENARIO,
        *,
        default_location: str | None = None,
        additional_scenario_paths: list[str | Path] | None = None,
    ) -> None:
        super().__init__(scenario_path, default_location=default_location)
        self._scenario_services: list[tuple[HistoricalReplayWeatherService, set[str]]] = []
        for path in additional_scenario_paths or []:
            candidate = Path(path)
            if not candidate.is_file() or candidate.resolve() == self.scenario_path.resolve():
                continue
            self._register_scenario(HistoricalReplayWeatherService(candidate))

    def _register_scenario(self, service: HistoricalReplayWeatherService) -> None:
        location = service.location or {}
        names = {
            _location_key(location.get("name")),
            _location_key(location.get("admin1")),
            _location_key(location.get("admin2")),
            _location_key(location.get("admin3")),
        }
        names.discard("")
        if names:
            self._scenario_services.append((service, names))

    def resolve(self, request: Mapping[str, Any]) -> dict[str, Any] | None:
        if not request or not bool(request.get("needed")):
            return None
        requested_key = _location_key(request.get("location") or self.default_location)
        if requested_key:
            best_match: tuple[int, HistoricalReplayWeatherService] | None = None
            for service, names in self._scenario_services:
                score = _location_match_score(requested_key, names)
                if _location_key(service.location.get("name")) == requested_key:
                    score += 1000
                if score and (best_match is None or score > best_match[0]):
                    best_match = (score, service)
            if best_match is not None:
                return best_match[1].resolve(request)
        return super().resolve(request)


def _location_match_score(requested: str, names: set[str]) -> int:
    """Prefer exact administrative names over broad parent-region matches."""
    scores = []
    for name in names:
        if name == requested:
            scores.append(1000 + len(name))
        elif name in requested or requested in name:
            scores.append(len(name))
    return max(scores, default=0)


def weather_mode_from_env() -> str:
    mode = os.getenv("WEATHER_MODE", "live").strip().lower()
    return mode or "live"


def build_weather_service_from_env() -> Any:
    if weather_mode_from_env() in {"replay", "historical_replay"}:
        default_snapshot = os.getenv(
            "WEATHER_DEFAULT_SNAPSHOT_FILE",
            str(DEFAULT_DISPLAY_REPLAY_SCENARIO),
        )
        additional_snapshots = [
            item.strip()
            for item in os.getenv("WEATHER_ADDITIONAL_SNAPSHOT_FILES", "")
            .replace(os.pathsep, ",")
            .split(",")
            if item.strip()
        ]
        return LocationAwareReplayWeatherService(
            os.getenv("WEATHER_SCENARIO_FILE", str(DEFAULT_REPLAY_SCENARIO)),
            default_location=os.getenv("WEATHER_SCENARIO_LOCATION") or None,
            additional_scenario_paths=[default_snapshot, *additional_snapshots],
        )
    config = QWeatherConfig.from_env()
    ledger_path = Path(
        os.getenv("WEATHER_USAGE_FILE", str(ROOT / "cache" / "weather_usage.json"))
    )
    monthly_limit = int(
        os.getenv("WEATHER_MONTHLY_LIMIT", str(DEFAULT_MONTHLY_LIMIT))
    )
    ledger = WeatherUsageLedger(ledger_path, monthly_limit)
    primary = QWeatherProvider(config, before_request=ledger.consume)
    snapshot = SnapshotWeatherProvider(
        ROOT / "experiments" / "providers" / "weather_snapshot"
    )
    provider = CompositeWeatherProvider(primary, snapshot)
    return WeatherContextService(
        provider,
        cache_dir=Path(
            os.getenv("WEATHER_CACHE_DIR", str(ROOT / "cache" / "weather_context"))
        ),
        current_ttl_s=int(
            os.getenv("WEATHER_CURRENT_TTL_S", str(DEFAULT_CURRENT_TTL_S))
        ),
        forecast_ttl_s=int(
            os.getenv("WEATHER_FORECAST_TTL_S", str(DEFAULT_FORECAST_TTL_S))
        ),
    )


def weather_to_prompt_text(weather: Mapping[str, Any] | None) -> str:
    if not weather:
        return ""
    summary = str(weather.get("summary_text") or "").strip()
    request = weather.get("request") or {}
    metadata = weather.get("metadata") or {}
    historical = metadata.get("mode") == "historical_replay"
    lines = [
        summary,
        (
            f"请求参数：地点={request.get('location') or '未知'}；"
            f"日期={request.get('date') or '未知'}；"
            f"预报天数={request.get('forecast_days') or 0}"
        ),
        (
            "使用规则：天气是环境上下文，不是知识库文献证据；"
            "不得生成 evidence_uid；缺失字段不得猜测；"
            "天气信息不能替代病虫害防治知识证据。"
        ),
    ]
    if historical:
        lines.insert(2, "时间口径：回答中的天气以此处给定的日期为准。")
        forecast_rows = (weather.get("forecast") or {}).get("days") or []
        if forecast_rows:
            first_date = forecast_rows[0].get("date")
            last_date = forecast_rows[-1].get("date")
            lines.insert(
                3,
                f"日期口径：日期是{request.get('date') or '未知'}；"
                f"后续{len(forecast_rows)}天严格指{first_date}至{last_date}，"
                "不包含该日期；回答不得把该日期算作未来天数。",
            )
    return "\n".join(line for line in lines if line)


def _parse_date(value: Any) -> Date | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return Date.fromisoformat(text[:10])
    except ValueError:
        return None


def _bounded_days(value: Any) -> int:
    try:
        days = int(value)
    except (TypeError, ValueError):
        days = 0
    return max(0, min(7, days))


def _cache_key(location: str, requested_date: Date, forecast_days: int) -> str:
    source = f"{location}|{requested_date.isoformat()}|{forecast_days}"
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:24]


def _summary_text(context: Mapping[str, Any]) -> str:
    request = context.get("request") or {}
    location = request.get("location") or "未知地区"
    parts = [f"{location} {request.get('date') or today_shanghai().isoformat()} 天气。"]
    values = context.get("values") or {}
    if values:
        parts.append(
            "当前/目标日："
            f"温度{_fmt(values.get('temperature_c'))}°C，"
            f"湿度{_fmt(values.get('humidity_pct'))}%，"
            f"降水{_fmt(values.get('precipitation_mm'))} mm，"
            f"风速{_fmt(values.get('wind_speed_ms'))} m/s。"
        )
    forecast = context.get("forecast") or {}
    rows = forecast.get("days") or []
    if rows:
        parts.append("逐日预报：" + "；".join(_format_day(row) for row in rows) + "。")
    return "".join(parts)


def _format_day(row: Mapping[str, Any]) -> str:
    return (
        f"{row.get('date')} {row.get('condition_day') or '天气未知'}，"
        f"{_fmt(row.get('temperature_min_c'))}–{_fmt(row.get('temperature_max_c'))}°C，"
        f"湿度{_fmt(row.get('humidity_pct'))}%，"
        f"降水{_fmt(row.get('precipitation_mm'))} mm，"
        f"降水概率{_fmt(row.get('precipitation_probability_pct'))}%"
    )


def _fmt(value: Any) -> str:
    if value is None:
        return "未知"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _string_or_none(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def _location_key(value: Any) -> str:
    text = str(value or "").strip()
    for suffix in ("省", "市", "县", "区"):
        text = text.replace(suffix, "")
    return "".join(text.split())


def _replay_day_values(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "temperature_c": row.get("temperature_avg_c"),
        "humidity_pct": row.get("humidity_pct"),
        "precipitation_mm": row.get("precipitation_mm"),
        "wind_speed_ms": row.get("wind_speed_ms"),
        "condition_day": row.get("condition_day"),
        "temperature_max_c": row.get("temperature_max_c"),
        "temperature_min_c": row.get("temperature_min_c"),
        "precipitation_probability_pct": row.get(
            "precipitation_probability_pct"
        ),
    }


def _replay_forecast_day(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "date": row.get("date"),
        "condition_day": row.get("condition_day"),
        "condition_night": row.get("condition_night"),
        "temperature_max_c": row.get("temperature_max_c"),
        "temperature_min_c": row.get("temperature_min_c"),
        "temperature_avg_c": row.get("temperature_avg_c"),
        "humidity_pct": row.get("humidity_pct"),
        "precipitation_mm": row.get("precipitation_mm"),
        "precipitation_probability_pct": row.get(
            "precipitation_probability_pct"
        ),
        "wind_speed_ms": row.get("wind_speed_ms"),
        "wind_speed_max_ms": row.get("wind_speed_max_ms"),
    }


def _replay_summary_text(context: Mapping[str, Any]) -> str:
    request = context.get("request") or {}
    values = context.get("values") or {}
    date_text = request.get("date") or "未知日期"
    location = (context.get("location") or {}).get("name") or "未知地区"
    parts = [
        f"{location} {date_text} 天气。",
        (
            "当日："
            f"日温{_fmt(values.get('temperature_min_c'))}–"
            f"{_fmt(values.get('temperature_max_c'))}°C，"
            f"日均温{_fmt(values.get('temperature_c'))}°C，"
            f"相对湿度{_fmt(values.get('humidity_pct'))}%，"
            f"降水{_fmt(values.get('precipitation_mm'))} mm，"
            f"风速{_fmt(values.get('wind_speed_ms'))} m/s。"
        ),
    ]
    rows = (context.get("forecast") or {}).get("days") or []
    if rows:
        parts.append(
            f"后续{len(rows)}天（不含{date_text}）："
            + "；".join(_format_day(row) for row in rows)
            + "。"
        )
    return "".join(parts)
