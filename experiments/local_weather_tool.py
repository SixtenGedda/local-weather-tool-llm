"""Local weather tool demo / smoke test using Open-Meteo.

The model is responsible for deciding whether to call get_weather and with which location.
This script executes the real Open-Meteo lookup and renders the result for the user.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
SYSTEM = (
    "You are a weather assistant. For weather or forecast questions, call get_weather exactly once "
    "when you can identify the location. If a weather question does not include a location, do not "
    "call the tool; ask which city the user means. For unrelated questions, do not call the tool "
    "and answer normally. Never invent weather data."
)
TOOL = {"type": "function", "function": {
    "name": "get_weather",
    "description": "Get current weather and a 3-day forecast for a location.",
    "parameters": {"type": "object", "properties": {
        "location": {"type": "string", "description": "City or place name, e.g. Gothenburg"}
    }, "required": ["location"]},
}}

WEATHER_CODE = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "depositing rime fog",
    51: "light drizzle", 53: "moderate drizzle", 55: "dense drizzle",
    56: "light freezing drizzle", 57: "dense freezing drizzle",
    61: "slight rain", 63: "moderate rain", 65: "heavy rain",
    66: "light freezing rain", 67: "heavy freezing rain",
    71: "slight snow fall", 73: "moderate snow fall", 75: "heavy snow fall",
    77: "snow grains",
    80: "slight rain showers", 81: "moderate rain showers", 82: "violent rain showers",
    85: "slight snow showers", 86: "heavy snow showers",
    95: "thunderstorm", 96: "thunderstorm with slight hail", 99: "thunderstorm with heavy hail",
}


def http_json(url: str, params: dict[str, Any], timeout: int = 20) -> dict:
    qs = urllib.parse.urlencode(params)
    req = urllib.request.Request(f"{url}?{qs}", headers={"User-Agent": "colab-weather-poc/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


CITY_ALIASES = {
    "göteborg": "Gothenburg", "goteborg": "Gothenburg",
    "malmö": "Malmo", "malmo": "Malmo",
    "stockholm": "Stockholm",
    "uppsala": "Uppsala",
    "västerås": "Vasteras", "vasteras": "Vasteras",
    "örebro": "Orebro", "orebro": "Orebro",
    "linköping": "Linkoping", "linkoping": "Linkoping",
    "helsingborg": "Helsingborg",
    "jönköping": "Jonkoping", "jonkoping": "Jonkoping",
    "norrköping": "Norrkoping", "norrkoping": "Norrkoping",
    "lund": "Lund",
    "umeå": "Umea", "umea": "Umea",
    "gävle": "Gavle", "gavle": "Gavle",
    "borås": "Boras", "boras": "Boras",
    "södertälje": "Sodertalje", "sodertalje": "Sodertalje",
    "eskilstuna": "Eskilstuna",
    "karlstad": "Karlstad",
    "växjö": "Vaxjo", "vaxjo": "Vaxjo",
    "halmstad": "Halmstad",
    "luleå": "Lulea", "lulea": "Lulea",
}


def _geocode_once(location: str) -> list[dict]:
    data = http_json(GEOCODE_URL, {"name": location, "count": 5, "language": "en", "format": "json"})
    return data.get("results") or []


def geocode(location: str) -> dict:
    q = (location or "").strip()
    candidates = [q]
    alias = CITY_ALIASES.get(q.casefold())
    if alias and alias.casefold() != q.casefold():
        candidates.append(alias)
    # simple ascii fold fallback
    folded = (q.lower()
              .replace("å", "a").replace("ä", "a").replace("ö", "o")
              .replace("é", "e").replace("è", "e").replace("ü", "u"))
    if folded and folded != q.casefold() and folded not in [c.casefold() for c in candidates]:
        candidates.append(folded)

    results = []
    for cand in candidates:
        results.extend(_geocode_once(cand))
        # stop early if we got a populated hit
        if any((r.get("population") or 0) > 0 for r in results):
            break
    if not results:
        raise ValueError(f"No location found for {location!r}")

    def score(r: dict) -> tuple:
        pop = r.get("population") or 0
        name = (r.get("name") or "").casefold()
        # prefer exact-ish match to any candidate
        exact = 1 if name in {c.casefold() for c in candidates} else 0
        return (exact, pop)

    r = max(results, key=score)
    return {
        "name": r.get("name"),
        "country": r.get("country"),
        "admin1": r.get("admin1"),
        "latitude": r.get("latitude"),
        "longitude": r.get("longitude"),
        "timezone": r.get("timezone"),
    }


def fetch_weather(location: str) -> dict:
    place = geocode(location)
    forecast = http_json(FORECAST_URL, {
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "current": "temperature_2m,apparent_temperature,precipitation,weather_code,wind_speed_10m",
        "hourly": "temperature_2m,apparent_temperature,precipitation_probability,precipitation,weather_code,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,precipitation_sum,sunrise,sunset",
        "timezone": "auto",
        "forecast_days": 16,
    })
    current = forecast.get("current", {})
    daily = forecast.get("daily", {})
    days = []
    for i, date in enumerate(daily.get("time", []) or []):
        code = (daily.get("weather_code") or [None])[i]
        days.append({
            "date": date,
            "condition": WEATHER_CODE.get(code, f"code {code}"),
            "temp_max_c": (daily.get("temperature_2m_max") or [None])[i],
            "temp_min_c": (daily.get("temperature_2m_min") or [None])[i],
            "precip_probability_max_pct": (daily.get("precipitation_probability_max") or [None])[i],
            "precip_sum_mm": (daily.get("precipitation_sum") or [None])[i],
            "sunrise": (daily.get("sunrise") or [None])[i],
            "sunset": (daily.get("sunset") or [None])[i],
        })

    hourly = forecast.get("hourly", {})
    hours = []
    for i, t in enumerate(hourly.get("time", []) or []):
        code = (hourly.get("weather_code") or [None])[i]
        hours.append({
            "time": t,
            "condition": WEATHER_CODE.get(code, f"code {code}"),
            "temperature_c": (hourly.get("temperature_2m") or [None])[i],
            "apparent_temperature_c": (hourly.get("apparent_temperature") or [None])[i],
            "precipitation_probability_pct": (hourly.get("precipitation_probability") or [None])[i],
            "precipitation_mm": (hourly.get("precipitation") or [None])[i],
            "wind_speed_kmh": (hourly.get("wind_speed_10m") or [None])[i],
        })

    code = current.get("weather_code")
    return {
        "location": {**place, "timezone": forecast.get("timezone", place.get("timezone"))},
        "current": {
            "time": current.get("time"),
            "condition": WEATHER_CODE.get(code, f"code {code}"),
            "temperature_c": current.get("temperature_2m"),
            "apparent_temperature_c": current.get("apparent_temperature"),
            "precipitation_mm": current.get("precipitation"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
        },
        "hourly": hours,
        "daily": days,
        "source": "Open-Meteo (https://open-meteo.com/)",
    }


MONTHS = {
    "januari":1,"jan":1,"january":1,
    "februari":2,"feb":2,"february":2,
    "mars":3,"mar":3,"march":3,
    "april":4,"apr":4,
    "maj":5,"may":5,
    "juni":6,"jun":6,"june":6,
    "juli":7,"jul":7,"july":7,
    "augusti":8,"aug":8,"august":8,
    "september":9,"sep":9,"sept":9,
    "oktober":10,"okt":10,"oct":10,"october":10,
    "november":11,"nov":11,
    "december":12,"dec":12,
}

def _resolve_month_day(month: int, day: int, now: datetime) -> datetime.date:
    year = now.year
    try:
        candidate = datetime(year, month, day).date()
    except ValueError:
        # fallback: clamp day
        candidate = datetime(year, month, min(day, 28)).date()
    # if date is far in past (>60 days), assume next year
    if (candidate - now.date()).days < -60:
        try:
            candidate = datetime(year + 1, month, day).date()
        except ValueError:
            candidate = datetime(year + 1, month, min(day, 28)).date()
    return candidate


def parse_when(question: str, now: datetime | None = None) -> dict:
    q = question.casefold()
    now = now or datetime.now()
    # Order matters: more specific first.
    if any(x in q for x in ["imorgon kväll", "imorgon kvall", "tomorrow evening", "tomorrow night"]):
        return {"kind": "hour_window", "day_offset": 1, "start": 18, "end": 23, "label": "imorgon kväll"}
    if any(x in q for x in ["imorgon morgon", "tomorrow morning"]):
        return {"kind": "hour_window", "day_offset": 1, "start": 6, "end": 10, "label": "imorgon morgon"}
    if any(x in q for x in ["imorgon eftermiddag", "tomorrow afternoon"]):
        return {"kind": "hour_window", "day_offset": 1, "start": 12, "end": 17, "label": "imorgon eftermiddag"}
    if any(x in q for x in ["ikväll", "i kväll", "tonight", "this evening"]):
        return {"kind": "hour_window", "day_offset": 0, "start": 18, "end": 23, "label": "ikväll"}
    if any(x in q for x in ["i morse", "this morning", "imorse"]):
        return {"kind": "hour_window", "day_offset": 0, "start": 6, "end": 10, "label": "i morse"}
    if any(x in q for x in ["i eftermiddag", "this afternoon"]):
        return {"kind": "hour_window", "day_offset": 0, "start": 12, "end": 17, "label": "i eftermiddag"}

    # Explicit ISO date: 2026-01-01
    m = re.search(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", q)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            target = datetime(y, mo, d).date()
            return {"kind": "date", "target_date": target.isoformat(), "label": target.isoformat()}
        except ValueError:
            pass

    # Swedish/English date: "1 januari", "january 1", "1 jan"
    m = re.search(r"\b(\d{1,2})(?:\.|e|a)?\s+(januari|februari|mars|april|maj|juni|juli|augusti|september|oktober|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|okt|oct|nov|dec|january|february|march|may|june|july|august|october|november|december)\b", q)
    if not m:
        m = re.search(r"\b(januari|februari|mars|april|maj|juni|juli|augusti|september|oktober|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|okt|oct|nov|dec|january|february|march|may|june|july|august|october|november|december)\s+(\d{1,2})\b", q)
        if m:
            month = MONTHS.get(m.group(1))
            day = int(m.group(2))
        else:
            month = None; day = None
    else:
        day = int(m.group(1))
        month = MONTHS.get(m.group(2))
    if month and day and 1 <= day <= 31:
        target = _resolve_month_day(month, day, now)
        # keep label close to user text
        label = f"{day} {m.group(2) if m and m.lastindex >= 2 else target.isoformat()}"
        return {"kind": "date", "target_date": target.isoformat(), "label": label.strip()}

    m = re.search(r"\b(?:kl\.?|klockan|at)\s*(\d{1,2})(?::(\d{2}))?\b", q)
    if m:
        hour = int(m.group(1))
        minute = int(m.group(2) or 0)
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            day_offset = 1 if any(x in q for x in ["imorgon", "tomorrow"]) else 0
            return {"kind": "hour", "day_offset": day_offset, "hour": hour, "minute": minute,
                    "label": f"kl {hour:02d}:{minute:02d}" + (" imorgon" if day_offset == 1 else "")}
    if any(x in q for x in ["imorgon", "tomorrow"]):
        return {"kind": "day", "day_offset": 1, "label": "imorgon" if any(x in q for x in ["imorgon", "i morgon"]) else "tomorrow"}
    if any(x in q for x in ["idag", "today"]):
        return {"kind": "day", "day_offset": 0, "label": "idag"}
    if any(x in q for x in ["nu", "now", "just nu", "right now", "currently", "at the moment"]):
        return {"kind": "current", "label": "nu"}
    return {"kind": "current_plus_daily", "label": "nu + 3 dagar"}


def _parse_iso_local(value: str, tz: ZoneInfo) -> datetime | None:
    if not value:
        return None
    try:
        # Open-Meteo returns local ISO times without offset when timezone=auto.
        dt = datetime.fromisoformat(value)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=tz)
    return dt.astimezone(tz)


def _hourly_for_window(hours: list[dict], tz: ZoneInfo, target_date, start_h: int, end_h: int) -> list[dict]:
    out = []
    for h in hours:
        dt = _parse_iso_local(h.get("time", ""), tz)
        if not dt or dt.date() != target_date:
            continue
        if start_h <= dt.hour <= end_h:
            out.append({**h, "_dt": dt})
    return out


def _format_hour_line(h: dict) -> str:
    dt = h.get("_dt")
    t = dt.strftime("%H:%M") if dt else h.get("time", "?")
    temp = h.get("temperature_c")
    app = h.get("apparent_temperature_c")
    prob = h.get("precipitation_probability_pct")
    mm = h.get("precipitation_mm")
    wind = h.get("wind_speed_kmh")
    return (f"- {t}: {h.get('condition')}, {temp}°C (känns som {app}°C), "
            f"nederbörd {mm} mm (sannolikhet {prob}%), vind {wind} km/h")


CONDITION_SV = {
    "clear sky": "klart", "mainly clear": "mest klart", "partly cloudy": "halvklart", "overcast": "mulet",
    "fog": "dimma", "depositing rime fog": "dimma med rimfrost",
    "light drizzle": "lätt duggregn", "moderate drizzle": "duggregn", "dense drizzle": "täta duggregn",
    "slight rain": "lätt regn", "moderate rain": "regn", "heavy rain": "kraftigt regn",
    "slight rain showers": "lätta regnskurar", "moderate rain showers": "regnskurar", "violent rain showers": "kraftiga regnskurar",
    "slight snow fall": "lätt snöfall", "moderate snow fall": "snöfall", "heavy snow fall": "kraftigt snöfall",
    "snow grains": "kornsnö", "slight snow showers": "lätta snöbyar", "heavy snow showers": "kraftiga snöbyar",
    "thunderstorm": "åska", "thunderstorm with slight hail": "åska med lätt hagel", "thunderstorm with heavy hail": "åska med kraftigt hagel",
}


def _cond_sv(condition: str) -> str:
    return CONDITION_SV.get((condition or "").casefold(), condition)


def _is_sv_question(question: str) -> bool:
    q = (question or "").casefold()
    return any(w in q for w in ["väder", "vädret", "imorgon", "ikväll", "i kväll", "regnar", "regn", "jacka", "paraply", "kallt", "varmt", "nu", "just nu", "idag"])


def _precip_text(prob: int | float | None, mm: float | int | None, sv: bool) -> str:
    parts = []
    if isinstance(mm, (int, float)):
        parts.append(f"{mm:g} mm")
    if isinstance(prob, (int, float)):
        parts.append(f"{prob:g}% chans" if sv else f"{prob:g}% chance")
    if not parts:
        return "nederbörd okänd" if sv else "precip unknown"
    return ("nederbörd " + ", ".join(parts)) if sv else ("precip " + ", ".join(parts))


def _advice(temp_min: float | None, precip_prob: float | None, precip_mm: float | None, wind_max: float | None, sv: bool) -> str | None:
    tips = []
    if isinstance(temp_min, (int, float)):
        if temp_min <= -5:
            tips.append("Ta på dig ordentligt varmt (vinterjacka, mössa och vantar)." if sv else "Dress very warmly (winter jacket, hat, gloves).")
        elif temp_min <= 0:
            tips.append("Ta en varm jacka." if sv else "Wear a warm jacket.")
        elif temp_min <= 8:
            tips.append("Ta gärna en jacka." if sv else "Bring a jacket.")
    wet = (isinstance(precip_prob, (int, float)) and precip_prob >= 40) or (isinstance(precip_mm, (int, float)) and precip_mm >= 0.2)
    if wet:
        tips.append("Ta gärna paraply eller regnkläder." if sv else "Bring an umbrella or rainwear.")
    if isinstance(wind_max, (int, float)) and wind_max >= 35:
        tips.append("Det kan blåsa en del." if sv else "It may be quite windy.")
    if not tips:
        return None
    return " ".join(tips[:2])


def _summarize_conditions(conds: list[str], sv: bool) -> str:
    cleaned = [c for c in conds if c]
    if not cleaned:
        return "okänt väder" if sv else "unknown conditions"
    # simplify to a few buckets
    buckets = []
    for c in cleaned:
        lc = c.casefold()
        if "thunder" in lc:
            b = "åska" if sv else "thunderstorms"
        elif "snow" in lc or "snö" in lc:
            b = "snö" if sv else "snow"
        elif "rain shower" in lc or "regnskur" in lc:
            b = "regnskurar" if sv else "rain showers"
        elif "rain" in lc or "drizzle" in lc or "regn" in lc or "dugg" in lc:
            b = "regn" if sv else "rain"
        elif "fog" in lc or "dimma" in lc:
            b = "dimma" if sv else "fog"
        elif "overcast" in lc or "mulet" in lc:
            b = "mulet" if sv else "overcast"
        elif "partly" in lc or "halvklart" in lc:
            b = "halvklart" if sv else "partly cloudy"
        elif "clear" in lc or "klart" in lc:
            b = "klart" if sv else "clear"
        else:
            b = _cond_sv(c) if sv else c
        if b not in buckets:
            buckets.append(b)
    if len(buckets) == 1:
        return buckets[0]
    if len(buckets) == 2:
        return (f"växlande {buckets[0]} och {buckets[1]}" if sv else f"mixed {buckets[0]} and {buckets[1]}")
    return (f"växlande {buckets[0]}, {buckets[1]} och {buckets[2]}" if sv else f"mixed {buckets[0]}, {buckets[1]} and {buckets[2]}")


def format_weather(data: dict, question: str = "", include_source: bool = False) -> str:
    """Deterministic, compact, human-readable summary from grounded Open-Meteo data.

    Intentionally rule-based (not LLM-generated) for reliability. The specialized model
    handles tool routing/location extraction; this function only formats verified data.
    """
    loc = data["location"]
    place = ", ".join([x for x in [loc.get("name"), loc.get("admin1"), loc.get("country")] if x])
    tz_name = loc.get("timezone") or "UTC"
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = ZoneInfo("UTC")
    sv = _is_sv_question(question)

    cur = data["current"]
    current_dt = _parse_iso_local(cur.get("time", ""), tz)
    now = current_dt or datetime.now(tz)
    when = parse_when(question)

    def fmt_place() -> str:
        # keep it short
        return loc.get("name") or place

    if when["kind"] in ("hour_window", "hour", "day", "date"):
        if when["kind"] == "date":
            from datetime import date as _date
            try:
                y,m,d = [int(x) for x in when["target_date"].split("-")]
                target_date = _date(y,m,d)
            except Exception:
                target_date = now.date()
        else:
            target_date = (now.date() + timedelta(days=when.get("day_offset", 0)))
        day_entry = next((d for d in data.get("daily", []) if d.get("date") == target_date.isoformat()), None)

        if when["kind"] in ("day", "date"):
            name = fmt_place()
            label = when["label"]
            if not day_entry:
                target_iso = target_date.isoformat()
                # explain if outside fetched range
                avail = [d.get("date") for d in data.get("daily", []) if d.get("date")]
                if avail and (target_iso < avail[0] or target_iso > avail[-1]):
                    if sv:
                        msg = f"Jag kan inte hämta dygnsprognos för {name} {label} ({target_iso}). Prognosen finns bara för {avail[0]} till {avail[-1]}."
                        return msg + (" (Källa: Open-Meteo)" if include_source else "")
                    msg = f"I can't fetch a daily forecast for {name} {label} ({target_iso}). Forecast is available only for {avail[0]} to {avail[-1]}."
                    return msg + (" (Source: Open-Meteo)" if include_source else "")
                msg = (f"Jag hittade ingen dygnsprognos för {name} {label} ({target_iso})." if sv else f"No daily forecast found for {name} {label} ({target_iso}).")
                return msg + ((" (Källa: Open-Meteo)" if sv else " (Source: Open-Meteo)") if include_source else "")
            cond = _cond_sv(day_entry['condition']) if sv else day_entry['condition']
            advice = _advice(day_entry.get('temp_min_c'), day_entry.get('precip_probability_max_pct'), day_entry.get('precip_sum_mm'), None, sv)
            if sv:
                msg = (f"{label.capitalize()} i {name} blir det {cond}, {day_entry['temp_min_c']}–{day_entry['temp_max_c']}°C. "
                       f"Nederbörd {day_entry['precip_sum_mm']} mm ({day_entry['precip_probability_max_pct']}% chans).")
            else:
                msg = (f"{label.capitalize()} in {name}: {cond}, {day_entry['temp_min_c']}–{day_entry['temp_max_c']}°C. "
                       f"Precip {day_entry['precip_sum_mm']} mm ({day_entry['precip_probability_max_pct']}% chance).")
            if advice:
                msg += " " + advice
            if include_source:
                msg += f" (Källa: Open-Meteo)" if sv else " (Source: Open-Meteo)"
            return msg

        if when["kind"] == "hour_window":
            window = _hourly_for_window(data.get("hourly", []), tz, target_date, when["start"], when["end"])
            name = fmt_place()
            label = when["label"]
            if not window:
                if day_entry:
                    cond = _cond_sv(day_entry['condition']) if sv else day_entry['condition']
                    if sv:
                        msg = f"{label.capitalize()} i {name}: ingen timvis prognos, men dagsprognosen är {cond}, {day_entry['temp_min_c']}–{day_entry['temp_max_c']}°C."
                    return msg + (" (Källa: Open-Meteo)" if include_source else "")
                    msg = f"{label.capitalize()} in {name}: no hourly forecast; day forecast {cond}, {day_entry['temp_min_c']}–{day_entry['temp_max_c']}°C."
                    return msg + (" (Source: Open-Meteo)" if include_source else "")
                msg = (f"Ingen prognos hittades för {name} {label}." if sv else f"No forecast found for {name} {label}.")
                return msg + (" (Källa: Open-Meteo)" if include_source and sv else (" (Source: Open-Meteo)" if include_source else ""))
            temps = [h["temperature_c"] for h in window if isinstance(h.get("temperature_c"), (int, float))]
            feels = [h["apparent_temperature_c"] for h in window if isinstance(h.get("apparent_temperature_c"), (int, float))]
            probs = [h["precipitation_probability_pct"] for h in window if isinstance(h.get("precipitation_probability_pct"), (int, float))]
            winds = [h["wind_speed_kmh"] for h in window if isinstance(h.get("wind_speed_kmh"), (int, float))]
            precip_mm = [h["precipitation_mm"] for h in window if isinstance(h.get("precipitation_mm"), (int, float))]
            cond = _summarize_conditions([h.get("condition", "") for h in window], sv)
            max_prob = max(probs) if probs else None
            max_mm = max(precip_mm) if precip_mm else None
            advice = _advice(min(temps) if temps else None, max_prob, max_mm, max(winds) if winds else None, sv)
            if sv:
                msg = f"{label.capitalize()} i {name} blir det {cond}, {min(temps):g}–{max(temps):g}°C"
                if feels:
                    msg += f" (känns som {min(feels):g}–{max(feels):g}°C)"
                msg += "."
                if (isinstance(max_prob, (int, float)) and max_prob >= 10) or (isinstance(max_mm, (int, float)) and max_mm > 0):
                    msg += f" Nederbörd {max_mm:g} mm (max {max_prob:g}% chans)."
                else:
                    msg += " Liten eller ingen risk för nederbörd."
                if winds:
                    msg += f" Vind {min(winds):g}–{max(winds):g} km/h."
            else:
                msg = f"{label.capitalize()} in {name}: {cond}, {min(temps):g}–{max(temps):g}°C"
                if feels:
                    msg += f" (feels like {min(feels):g}–{max(feels):g}°C)"
                msg += "."
                if (isinstance(max_prob, (int, float)) and max_prob >= 10) or (isinstance(max_mm, (int, float)) and max_mm > 0):
                    msg += f" Precip {max_mm:g} mm (max {max_prob:g}% chance)."
                else:
                    msg += " Little or no precipitation."
                if winds:
                    msg += f" Wind {min(winds):g}–{max(winds):g} km/h."
            if advice:
                msg += " " + advice
            if include_source:
                msg += " (Källa: Open-Meteo)" if sv else " (Source: Open-Meteo)"
            return msg

        if when["kind"] == "hour":
            target_dt = datetime(target_date.year, target_date.month, target_date.day, when["hour"], when.get("minute", 0), tzinfo=tz)
            best = None; best_diff = None
            for h in data.get("hourly", []):
                dt = _parse_iso_local(h.get("time", ""), tz)
                if not dt:
                    continue
                diff = abs((dt - target_dt).total_seconds())
                if best_diff is None or diff < best_diff:
                    best_diff = diff; best = {**h, "_dt": dt}
            name = fmt_place()
            if best and best_diff is not None and best_diff <= 90 * 60:
                dt = best["_dt"]; t = dt.strftime('%H:%M')
                cond = _cond_sv(best.get('condition','')) if sv else best.get('condition')
                advice = _advice(best.get('temperature_c'), best.get('precipitation_probability_pct'), best.get('precipitation_mm'), best.get('wind_speed_kmh'), sv)
                if sv:
                    msg = f"Vädret i {name} {when['label']} (runt {t}) ser ut att bli {cond}, {best.get('temperature_c')}°C (känns som {best.get('apparent_temperature_c')}°C)."
                    msg += f" {_precip_text(best.get('precipitation_probability_pct'), best.get('precipitation_mm'), sv)}, vind {best.get('wind_speed_kmh')} km/h."
                else:
                    msg = f"Weather in {name} {when['label']} (around {t}): {cond}, {best.get('temperature_c')}°C (feels like {best.get('apparent_temperature_c')}°C)."
                    msg += f" Precip {best.get('precipitation_mm')} mm ({best.get('precipitation_probability_pct')}% chance), wind {best.get('wind_speed_kmh')} km/h."
                if advice:
                    msg += " " + advice
                if include_source:
                    msg += " (Källa: Open-Meteo)" if sv else " (Source: Open-Meteo)"
                return msg
            msg = (f"Ingen timvis prognos hittades för {name} {when['label']}." if sv else f"No hourly forecast found for {name} {when['label']}.")
            if include_source:
                msg += " (Källa: Open-Meteo)" if sv else " (Source: Open-Meteo)"
            return msg

    # Current + next 3 days (compact)
    name = fmt_place()
    cond = _cond_sv(cur.get('condition','')) if sv else cur.get('condition')
    advice = _advice(cur.get('temperature_c'), None, cur.get('precipitation_mm'), cur.get('wind_speed_kmh'), sv)
    if sv:
        msg = f"Just nu i {name} är det {cond}, {cur.get('temperature_c')}°C (känns som {cur.get('apparent_temperature_c')}°C), vind {cur.get('wind_speed_kmh')} km/h."
        d0 = (data.get("daily") or [{}])[0]
        if d0:
            msg += f" I dag {d0.get('temp_min_c')}–{d0.get('temp_max_c')}°C."
    else:
        msg = f"Right now in {name}: {cond}, {cur.get('temperature_c')}°C (feels like {cur.get('apparent_temperature_c')}°C), wind {cur.get('wind_speed_kmh')} km/h."
        d0 = (data.get("daily") or [{}])[0]
        if d0:
            msg += f" Today {d0.get('temp_min_c')}–{d0.get('temp_max_c')}°C."
    if advice:
        msg += " " + advice
    if include_source:
        msg += " (Källa: Open-Meteo)" if sv else " (Source: Open-Meteo)"
    return msg


def chat(model: str, messages: list[dict], tools: list[dict] | None = None, timeout: int = 240) -> dict:
    body = {"model": model, "messages": messages, "stream": False, "think": False,
            "options": {"temperature": 0, "num_predict": 180}}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)["message"]


def build_raw_prompt(question: str) -> str:
    # Fallback for models whose Ollama chat tool-calling parsing returns empty output.
    # Uses the same structure as training/evaluation.
    tool_json = json.dumps(TOOL, ensure_ascii=False)
    return f"""<|im_start|>system
{SYSTEM}

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tool_json}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call><|im_end|>
<|im_start|>user
{question}<|im_end|>
<|im_start|>assistant
<think>

</think>

"""


def generate_raw(model: str, question: str, timeout: int = 240) -> str:
    body = {
        "model": model,
        "prompt": build_raw_prompt(question),
        "stream": False,
        "raw": True,
        "options": {"temperature": 0, "num_predict": 180},
    }
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response).get("response", "")


def parse_call(text: str) -> dict | None:
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(1))
    except Exception:
        return None
    if obj.get("name") != "get_weather":
        return None
    args = obj.get("arguments")
    return args if isinstance(args, dict) else None


def _norm_num_token(s: str) -> str:
    s = s.replace(",", ".")
    try:
        if "." in s:
            return str(float(s))
        return str(int(s))
    except Exception:
        return s


def _extract_numbers(text: str) -> set[str]:
    return {_norm_num_token(x) for x in re.findall(r"(?<![A-Za-z])[-+]?\d+(?:[\.,]\d+)?", text or "")}


def _extract_dates_times(text: str) -> tuple[set[str], set[str]]:
    dates = set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text or ""))
    times = set(re.findall(r"\b\d{1,2}:\d{2}\b", text or ""))
    return dates, times


def build_fact_block(data: dict, question: str = "") -> str:
    """Compact grounded facts for NLG. Contains only real values from tool result."""
    loc = data["location"]
    place = ", ".join([x for x in [loc.get("name"), loc.get("admin1"), loc.get("country")] if x])
    tz_name = loc.get("timezone") or "UTC"
    try:
        tz = ZoneInfo(tz_name)
    except Exception:
        tz = ZoneInfo("UTC")
    when = parse_when(question)
    cur = data["current"]
    lines = [
        f"Plats: {place}",
        f"Tidszon: {tz_name}",
        f"Nuvarande observation ({cur.get('time')}): {cur.get('condition')}, temperatur {cur.get('temperature_c')}°C, känns som {cur.get('apparent_temperature_c')}°C, vind {cur.get('wind_speed_kmh')} km/h, nederbörd {cur.get('precipitation_mm')} mm.",
        f"Efterfrågad tid: {when.get('label')}",
    ]

    target_date = None
    now_dt = _parse_iso_local(cur.get("time", ""), tz) or datetime.now(tz)
    if when["kind"] in ("hour_window", "hour", "day"):
        target_date = (now_dt.date() + timedelta(days=when.get("day_offset", 0)))
        lines.append(f"Måldatum: {target_date.isoformat()}")

    if when["kind"] == "hour_window" and target_date:
        window = _hourly_for_window(data.get("hourly", []), tz, target_date, when["start"], when["end"])
        lines.append(f"Tidsfönster: {when['start']:02d}:00-{when['end']:02d}:00 lokal tid")
        for h in window:
            dt = h.get("_dt")
            lines.append(
                f"- {dt.strftime('%H:%M')}: {h.get('condition')}, temp {h.get('temperature_c')}°C, känns som {h.get('apparent_temperature_c')}°C, "
                f"nederbörd {h.get('precipitation_mm')} mm, nederbördssannolikhet {h.get('precipitation_probability_pct')}%, vind {h.get('wind_speed_kmh')} km/h"
            )
        if not window:
            lines.append("- Ingen timvis data hittades i fönstret.")
    elif when["kind"] == "hour" and target_date:
        target_dt = datetime(target_date.year, target_date.month, target_date.day, when["hour"], when.get("minute", 0), tzinfo=tz)
        best = None; best_diff = None
        for h in data.get("hourly", []):
            dt = _parse_iso_local(h.get("time", ""), tz)
            if not dt:
                continue
            diff = abs((dt - target_dt).total_seconds())
            if best_diff is None or diff < best_diff:
                best_diff = diff; best = {**h, "_dt": dt}
        lines.append(f"Måltid: {target_dt.strftime('%H:%M')} lokal tid")
        if best and best_diff is not None and best_diff <= 90 * 60:
            dt = best["_dt"]
            lines.append(
                f"- Närmaste timme {dt.strftime('%H:%M')}: {best.get('condition')}, temp {best.get('temperature_c')}°C, känns som {best.get('apparent_temperature_c')}°C, "
                f"nederbörd {best.get('precipitation_mm')} mm, nederbördssannolikhet {best.get('precipitation_probability_pct')}%, vind {best.get('wind_speed_kmh')} km/h"
            )
        else:
            lines.append("- Ingen timvis data nära måltiden.")
    elif when["kind"] == "day" and target_date:
        day_entry = next((d for d in data.get("daily", []) if d.get("date") == target_date.isoformat()), None)
        if day_entry:
            lines.append(
                f"Dagsprognos: {day_entry['condition']}, min {day_entry['temp_min_c']}°C, max {day_entry['temp_max_c']}°C, "
                f"nederbördssannolikhet max {day_entry['precip_probability_max_pct']}%, nederbördssumma {day_entry['precip_sum_mm']} mm."
            )
        window = _hourly_for_window(data.get("hourly", []), tz, target_date, 0, 23)
        for h in window:
            if h.get("_dt") and h["_dt"].hour in {8, 12, 18, 20}:
                dt = h["_dt"]
                lines.append(
                    f"- {dt.strftime('%H:%M')}: {h.get('condition')}, temp {h.get('temperature_c')}°C, känns som {h.get('apparent_temperature_c')}°C, "
                    f"nederbörd {h.get('precipitation_mm')} mm, nederbördssannolikhet {h.get('precipitation_probability_pct')}%, vind {h.get('wind_speed_kmh')} km/h"
                )
    else:
        lines.append("Kommande dygn:")
        for d in data.get("daily", [])[:3]:
            lines.append(
                f"- {d['date']}: {d['condition']}, min {d['temp_min_c']}°C, max {d['temp_max_c']}°C, "
                f"nederbördssannolikhet max {d['precip_probability_max_pct']}%, nederbördssumma {d['precip_sum_mm']} mm"
            )
    lines.append(f"Källa: {data.get('source')}")
    return "\n".join(lines)


def generate_text(model: str, messages: list[dict], timeout: int = 240) -> str:
    body = {"model": model, "messages": messages, "stream": False, "think": False,
            "options": {"temperature": 0.2, "num_predict": 220}}
    req = urllib.request.Request(OLLAMA_URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        msg = json.load(response).get("message", {})
    text = (msg.get("content") or "").strip()
    if text:
        return text
    # Fallback to raw generate if chat returns empty (seen with this model in some modes)
    prompt = "<|im_start|>system\n" + messages[0]["content"] + "<|im_end|>\n"
    for m in messages[1:]:
        role = m["role"]
        prompt += f"<|im_start|>{role}\n{m['content']}<|im_end|>\n"
    prompt += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    body = {"model": model, "prompt": prompt, "stream": False, "raw": True, "options": {"temperature": 0.2, "num_predict": 220}}
    req = urllib.request.Request("http://127.0.0.1:11434/api/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return (json.load(response).get("response") or "").strip()


def validate_natural_answer(answer: str, fact_block: str, data: dict, question: str) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    text = (answer or "").strip()
    if len(text) < 20:
        reasons.append("too_short")
    if "<tool_call>" in text or "</tool_call>" in text:
        reasons.append("tool_markup")
    lower = text.casefold()
    if any(x in lower for x in ["jag kan inte", "kan inte göra en prognos", "kan inte svara", "i cannot provide weather", "as an ai"]):
        # refusal despite having facts
        reasons.append("refusal")

    fact_nums = _extract_numbers(fact_block)
    ans_nums = _extract_numbers(text)
    extra_nums = sorted(ans_nums - fact_nums)
    if extra_nums:
        reasons.append(f"extra_numbers:{extra_nums[:5]}")

    fact_dates, fact_times = _extract_dates_times(fact_block)
    ans_dates, ans_times = _extract_dates_times(text)
    if ans_dates - fact_dates:
        reasons.append(f"extra_dates:{sorted(ans_dates - fact_dates)[:3]}")
    # allow times that appear as hour references if equivalent hour exists in facts (e.g. 18:00 vs 18.00 not used)
    extra_times = ans_times - fact_times
    # tolerate hour-only mentions by checking "HH:00" not required; we only flag explicit HH:MM mismatches
    if extra_times:
        reasons.append(f"extra_times:{sorted(extra_times)[:5]}")

    place = (data.get("location", {}).get("name") or "").strip()
    if place and place.casefold().split()[0] not in lower:
        reasons.append("missing_place")

    # risky weather words not present in facts
    risky = ["storm", "thunder", "hail", "heatwave", "blizzard", "typhoon", "hurricane", "tornado", "snöstorm", "åska", "hagel"]
    for w in risky:
        if w in lower and w not in fact_block.casefold():
            reasons.append(f"risky_word:{w}")

    # for current questions, require the actual current temperature to appear
    when = parse_when(question)
    cur = data.get("current", {})
    if when["kind"] in ("current", "current_plus_daily"):
        cur_temp = cur.get("temperature_c")
        if cur_temp is not None:
            cur_norm = _norm_num_token(str(cur_temp))
            if cur_norm not in ans_nums:
                reasons.append("missing_current_temp")
        # also require at least 2 numbers total for a real answer
        if len(ans_nums) < 2:
            reasons.append("too_few_numbers")

    # for explicit time windows/days, require at least one time/date anchor and enough numbers
    if when["kind"] in ("hour_window", "hour", "day"):
        has_target_date = any(d in text for d in (fact_dates or set()))
        has_time = bool(ans_times & fact_times)
        has_day_word = any(w in lower for w in ["imorgon", "tomorrow", "idag", "today", "ikväll", "tonight", "kväll", "evening", "morgon", "morning", "eftermiddag", "afternoon"])
        if not (has_target_date or has_time or has_day_word):
            reasons.append("missing_time_context")
        if len(ans_nums) < 2:
            reasons.append("too_few_numbers")

    # general sanity: answers should contain some numeric fact
    if len(ans_nums) == 0:
        reasons.append("no_numbers")

    return (len(reasons) == 0), reasons


def naturalize_answer(model: str, question: str, data: dict, grounded_answer: str) -> dict:
    fact_block = build_fact_block(data, question=question)
    system = (
        "Du är en hjälpsam väderassistent. Skriv ett kort, naturligt svar på svenska eller samma språk som frågan. "
        "Använd ENDAST fakta från faktablocket. Du får inte ändra några siffror, enheter, datum, tider eller platsnamn. "
        "Lägg inte till väderfakta som inte finns i faktablocket. Hitta inte på. "
        "Om frågan gäller en viss tid (t.ex. imorgon kväll eller ett klockslag), svara om den tiden. "
        "Om frågan gäller nu, nämn aktuell temperatur."
    )
    user = f"Fråga: {question}\n\nFaktablock (enda tillåtna källan):\n{fact_block}\n\nSvara naturligt men faktatroget."
    answer = generate_text(model, [{"role": "system", "content": system}, {"role": "user", "content": user}])
    ok, reasons = validate_natural_answer(answer, fact_block, data, question)
    if ok:
        # append source if missing
        if "open-meteo" not in answer.casefold() and data.get("source"):
            answer = answer.rstrip() + f"\nKälla: {data['source']}"
        return {"answer": answer, "style": "natural", "fallback": False, "validation": {"ok": True, "reasons": []}, "fact_block": fact_block}
    return {"answer": grounded_answer, "style": "grounded", "fallback": True, "validation": {"ok": False, "reasons": reasons}, "fact_block": fact_block, "rejected_answer": answer}


WEATHER_INTENT_RE = re.compile(
    r"\b(väder|vädret|forecast|weather|regn|rain|snö|snow|temperatur|temperature|temp|grader|degree|degrees|"
    r"blås|wind|sol|sun|moln|cloud|cloudy|storm|åska|thunder|dimma|fog|varmt|kallt|hot|cold|jacka|jacket|paraply|umbrella)\b",
    re.I,
)
LOCATION_STOPWORDS = set("""
väder vädret prognos forecast weather temperature temp temperaturen grader degree degrees
regn rain snö snow sol sun moln cloud cloudy storm åska thunder dimma fog dimmig foggy
varmt kallt hot cold jacket jacka paraply umbrella coat
idag today's today imorgon tomorrow ikväll kväll tonight evening morning morgon imorse nu just now currently right moment
i in på on för for around runt nära near vid till to from outside ute där there here här
vad whats what's what is är blir kommer det ska hur how will it be do need should we a an the please me you
och and or eller om if
den här denna this nästa next week vecka helg weekend
måndag tisdag onsdag torsdag fredag lördag söndag monday tuesday wednesday thursday friday saturday sunday
januari februari mars april maj juni juli augusti september oktober november december jan feb mar apr jun jul aug sep sept okt oct nov dec january february march may june july august october november december
kl klockan at oclock
""".split())


def extract_location_candidate(question: str) -> str | None:
    """Heuristic fallback: extract a likely place name when model misses a tool call."""
    if not WEATHER_INTENT_RE.search(question or ""):
        return None
    cleaned = re.sub(r"[?!.,;:/()\"'`]", " ", question)
    tokens = [t for t in cleaned.split() if t]
    kept: list[str] = []
    for t in tokens:
        tl = t.casefold()
        if tl in LOCATION_STOPWORDS:
            continue
        if re.fullmatch(r"\d{1,4}", tl):
            continue
        if len(tl) <= 1:
            continue
        kept.append(t)
    if not kept or len(kept) > 4:
        return None
    candidate = " ".join(kept).strip()
    # avoid returning generic leftovers
    if candidate.casefold() in LOCATION_STOPWORDS:
        return None
    return candidate


def run_once(model: str, question: str, execute_tool: bool = True, style: str = "deterministic", show_source: bool = False) -> dict:
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    first = chat(model, messages, [TOOL])
    calls = first.get("tool_calls") or []
    text = first.get("content") or ""
    parsed = parse_call(text)
    # Prefer structured tool_calls; fall back to parsed XML if present.
    call = None
    if calls:
        fn = calls[0].get("function", {})
        if fn.get("name") == "get_weather" and isinstance(fn.get("arguments"), dict):
            call = fn["arguments"]
    if call is None:
        call = parsed
    raw_fallback = None
    if not call and not text.strip():
        # Some Ollama chat tool-calling paths return empty content for this model;
        # fall back to raw prompt generation which preserves the trained format.
        raw_fallback = generate_raw(model, question)
        text = raw_fallback
        parsed = parse_call(text)
        call = parsed
    heuristic_location = None
    if not call:
        # Pragmatic fallback for small-model misses (e.g. lowercase/non-English forms).
        # Only used for weather-intent questions; geocoding validates the candidate.
        candidate = extract_location_candidate(question)
        if candidate:
            heuristic_location = candidate
            call = {"location": candidate}
    if not call:
        return {"question": question, "tool_called": False, "answer": text, "raw": first, "raw_fallback": raw_fallback}

    location = call.get("location")
    if not isinstance(location, str) or not location.strip():
        return {"question": question, "tool_called": True, "error": "invalid location argument", "raw": first}

    if not execute_tool:
        return {"question": question, "tool_called": True, "location": location, "raw": first, "heuristic_location": heuristic_location}

    try:
        weather = fetch_weather(location)
    except Exception as e:
        # If heuristic guessed wrong, fall back to the model's original no-tool answer.
        if heuristic_location:
            return {"question": question, "tool_called": False, "answer": text, "raw": first, "heuristic_location": heuristic_location, "error": str(e)}
        return {"question": question, "tool_called": True, "location": location, "error": str(e)}

    # Default: deterministic, rule-based natural formatting from verified API data.
    # This is transparent (not pretending to be LLM prose) and reliable.
    deterministic_answer = format_weather(weather, question=question, include_source=show_source)
    if style in ("deterministic", "grounded", "natural"):
        return {"question": question, "tool_called": True, "location": location, "tool_result": weather,
                "answer": deterministic_answer, "style": "deterministic", "fallback": False, "heuristic_location": heuristic_location}

    # Experimental: let the specialized model phrase the answer, but validate against facts.
    natural = naturalize_answer(model, question, weather, deterministic_answer)
    return {"question": question, "tool_called": True, "location": location, "tool_result": weather,
            "answer": natural["answer"], "style": "llm", "fallback": natural["fallback"], "naturalization": natural, "heuristic_location": heuristic_location}


def smoke_test() -> int:
    cases = ["Gothenburg", "Stockholm", "London"]
    ok = True
    for city in cases:
        try:
            data = fetch_weather(city)
            name = data["location"]["name"]
            cur = data["current"]["temperature_c"]
            print(f"SMOKE {city}: {name} current={cur}C source={data['source']}")
        except Exception as e:
            ok = False
            print(f"SMOKE {city}: FAIL {e}")
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:0.6b")
    ap.add_argument("--question")
    ap.add_argument("--smoke", action="store_true", help="Run real Open-Meteo smoke test and exit")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--no-tool-exec", action="store_true", help="Only show parsed tool call; do not fetch weather")
    ap.add_argument("--style", choices=["deterministic", "llm"], default="deterministic",
                    help="deterministic=regelbaserad, grounded formatering (pålitlig); llm=experimentell formulering av modellen med guardrails/fallback")
    ap.add_argument("--show-meta", action="store_true", help="Visa stil/fallback/validering")
    ap.add_argument("--show-tool-call", action="store_true", help="Visa modellens tool-call")
    ap.add_argument("--show-source", action="store_true", help="Visa källa i svaret")
    args = ap.parse_args()

    if args.smoke:
        raise SystemExit(smoke_test())

    if args.question:
        result = run_once(args.model, args.question, execute_tool=not args.no_tool_exec, style=args.style, show_source=args.show_source)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result.get("tool_called") and result.get("answer"):
            print("\n" + result["answer"])
        elif result.get("answer"):
            print("\n" + result["answer"])
        return

    if not args.interactive:
        ap.error("Use --smoke, --question, or --interactive")

    print(f"Local weather tool demo using model={args.model}. Type /quit to exit.")
    print(f"Style: {args.style} (deterministic=regelbaserad grounded; llm=experimentell med guardrails)")
    while True:
        try:
            q = input("\nYou> ").strip()
        except EOFError:
            break
        if not q:
            continue
        if q in {"/quit", "/exit"}:
            break
        result = run_once(args.model, q, execute_tool=not args.no_tool_exec, style=args.style, show_source=args.show_source)
        if result.get("tool_called"):
            if args.show_tool_call:
                print(f"Tool call: get_weather(location={result.get('location')!r})")
            if args.show_meta:
                print(f"[style={result.get('style')} fallback={result.get('fallback')}]")
            if result.get("error"):
                print(f"Tool error: {result['error']}")
            else:
                print(result.get("answer", ""))
        else:
            print(result.get("answer", "").strip() or "(no answer)")
    print("Bye.")


if __name__ == "__main__":
    main()
