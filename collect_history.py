from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from dateutil import parser as dtparser
from playwright.sync_api import sync_playwright

from known_exceptions import MATCH_EXCEPTIONS, fallback_lineup
from rapidfuzz import fuzz, process
from tqdm import tqdm

OFFICIAL_BASE = "https://www.athletic-club.eus"
ATHLETIC_NAME = "Athletic Club"
START_DATE_DEFAULT = "2026-07-15"
SEASON_DEFAULT = "2026-27"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/155 Safari/537.36"
    ),
    "Accept-Language": "es-ES,es;q=0.9,en;q=0.7",
}

KNOWN_ALIASES = {
    "unai simon": "Unai Simón",
    "padilla": "Álex Padilla",
    "alex padilla": "Álex Padilla",
    "vivian": "Dani Vivian",
    "paredes": "Aitor Paredes",
    "yeray": "Yeray Álvarez",
    "prados": "Beñat Prados",
    "berenguer": "Álex Berenguer",
    "williams": "Iñaki Williams",
    "inaki williams": "Iñaki Williams",
    "nico williams": "Nico Williams",
    "guruzeta": "Gorka Guruzeta",
    "areso": "Jesús Areso",
    "laporte": "Aymeric Laporte",
    "h rincon": "Hugo Rincón",
    "ruiz de galarreta": "Iñigo Ruiz de Galarreta",
    "r de galarreta": "Iñigo Ruiz de Galarreta",
    "yuri": "Yuri Berchiche",
    "jauregizar": "Mikel Jauregizar",
    "rego": "Alejandro Rego",
    "maroan": "Maroan Sannadi",
    "nico serrano": "Nico Serrano",
    "navarro": "Robert Navarro",
    "robert navarro": "Robert Navarro",
    "gerenabarrena": "Beñat Gerenabarrena",
    "djalo": "Álvaro Djaló",
    "canales": "Peio Canales",
    "johaneko": "Johaneko Louis-Jean",
    "egiluz": "Unai Eguíluz",
    "o sancet": "Oihan Sancet",
    "sancet": "Oihan Sancet",
}


@dataclass
class WarningRow:
    stage: str
    key: str
    message: str


def strip_accents(value: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", value or "") if not unicodedata.combining(c))


def norm_name(value: str) -> str:
    value = strip_accents(value or "").lower().replace("’", "'")
    value = re.sub(r"[^a-z0-9 ]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def canonical_player_name(value: str, squad_names: list[str]) -> str:
    n = norm_name(value)
    if n in KNOWN_ALIASES:
        return KNOWN_ALIASES[n]
    if not squad_names or not n:
        return value.strip()
    norm_to_original = {norm_name(x): x for x in squad_names}
    if n in norm_to_original:
        return norm_to_original[n]
    match = process.extractOne(n, list(norm_to_original), scorer=fuzz.WRatio)
    if match and match[1] >= 88:
        return norm_to_original[match[0]]
    return value.strip()


def save_df(rows: Iterable[dict[str, Any]], path: Path, sort_by: list[str] | None = None) -> pd.DataFrame:
    df = pd.DataFrame(list(rows))
    if sort_by and not df.empty:
        cols = [c for c in sort_by if c in df.columns]
        if cols:
            df = df.sort_values(cols, kind="stable")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


def clean_lines_from_html(html: str) -> list[str]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    return [re.sub(r"\s+", " ", x).strip() for x in soup.stripped_strings if x.strip()]


class CachedRequests:
    def __init__(self, raw_dir: Path, refresh: bool = False, sleep_seconds: float = 0.25):
        self.raw_dir = raw_dir
        self.refresh = refresh
        self.sleep_seconds = sleep_seconds
        self.session = requests.Session()
        self.session.headers.update(HEADERS)

    @staticmethod
    def _safe_name(url: str, suffix: str) -> str:
        digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
        parsed = urlparse(url)
        stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", parsed.path.strip("/"))[-120:]
        return f"{stem}_{digest}.{suffix}"

    def get_text(self, url: str, namespace: str) -> str:
        folder = self.raw_dir / namespace
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / self._safe_name(url, "html")
        if path.exists() and not self.refresh:
            return path.read_text(encoding="utf-8")
        r = self.session.get(url, timeout=30)
        r.raise_for_status()
        r.encoding = r.apparent_encoding or r.encoding
        text = r.text
        path.write_text(text, encoding="utf-8")
        time.sleep(self.sleep_seconds)
        return text


class RenderedBrowser:
    def __init__(self, raw_dir: Path, refresh: bool = False, headless: bool = True):
        self.raw_dir = raw_dir
        self.refresh = refresh
        self.headless = headless
        self._pw = None
        self._browser = None
        self._page = None

    @staticmethod
    def _safe_name(url: str) -> str:
        digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
        parsed = urlparse(url)
        stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", parsed.path.strip("/"))[-120:]
        return f"{stem}_{digest}.html"

    def __enter__(self):
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=self.headless)
        context = self._browser.new_context(
            user_agent=HEADERS["User-Agent"],
            locale="es-ES",
            timezone_id="Europe/Madrid",
        )
        self._page = context.new_page()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._browser:
            self._browser.close()
        if self._pw:
            self._pw.stop()

    def get_html(self, url: str, namespace: str, wait_ms: int = 1800) -> str:
        folder = self.raw_dir / namespace
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / self._safe_name(url)
        if path.exists() and not self.refresh:
            return path.read_text(encoding="utf-8")
        assert self._page is not None
        self._page.goto(url, wait_until="domcontentloaded", timeout=60000)
        try:
            self._page.wait_for_load_state("networkidle", timeout=15000)
        except Exception:
            pass
        self._page.wait_for_timeout(wait_ms)
        html = self._page.content()
        path.write_text(html, encoding="utf-8")
        return html

    def get_links(self, url: str, namespace: str) -> tuple[str, list[str]]:
        html = self.get_html(url, namespace)
        assert self._page is not None
        hrefs = self._page.locator("a[href]").evaluate_all("els => els.map(e => e.href)")
        return html, hrefs


def official_schedule_url(season: str) -> str:
    return f"{OFFICIAL_BASE}/equipos/athletic-club/{season}/partidos/"


def official_squad_url(season: str) -> str:
    return f"{OFFICIAL_BASE}/equipos/athletic-club/{season}/plantilla/"


def discover_official_match_pages(browser: RenderedBrowser, season: str) -> list[str]:
    url = official_schedule_url(season)
    html, hrefs = browser.get_links(url, f"official/{season}/schedule")
    urls: set[str] = set()
    pattern = re.compile(
        rf"/equipos/athletic-club/{re.escape(season)}/[^/]+/partidos/[^/]+/\d+_\d+/?$"
    )
    for href in hrefs:
        parsed = urlparse(href)
        if pattern.search(parsed.path):
            urls.add(f"{parsed.scheme}://{parsed.netloc}{parsed.path.rstrip('/')}/")

    # Fallback: algunos builds dejan las rutas dentro de JSON hidratado.
    if not urls:
        raw = html.replace("\\/", "/")
        for m in re.findall(
            rf"(/equipos/athletic-club/{re.escape(season)}/[^\"'< ]+/partidos/[^\"'< ]+/\d+_\d+/?)",
            raw,
        ):
            urls.add(urljoin(OFFICIAL_BASE, m.rstrip("/") + "/"))
    return sorted(urls)


def parse_squad(html: str) -> list[dict[str, Any]]:
    lines = clean_lines_from_html(html)
    category_map = {
        "porteros": "GK",
        "defensas": "DEF",
        "centrocampistas": "MID",
        "delanteros": "FWD",
    }
    current_pos = None
    pending_shirt: int | None = None
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    ignored = {
        "ver ficha", "anterior", "siguiente", "plantilla", "partidos", "clasificacion",
        "estadisticas", "cedidos", "imagen", "no hay resultados", "no hay estadisticas disponibles"
    }
    for line in lines:
        n = norm_name(line)
        if n in category_map:
            current_pos = category_map[n]
            pending_shirt = None
            continue
        if n == "equipo tecnico":
            break
        if current_pos is None:
            continue
        if re.fullmatch(r"\d{1,2}", line):
            pending_shirt = int(line)
            continue
        m = re.match(r"^(?:(\d{1,2})\s+)(.+)$", line)
        if m:
            shirt = int(m.group(1))
            name = m.group(2).strip()
        else:
            shirt = pending_shirt
            name = line.strip()
        pending_shirt = None
        if n in ignored or re.fullmatch(r"\d+", name):
            continue
        if len(name) < 2 or len(name) > 50:
            continue
        if any(x in n for x in ["temporada", "athletic club website", "patrocinadores", "fecha y hora", "jornada", "entradas", "athletic play"]):
            continue
        key = norm_name(name)
        if key in seen:
            continue
        seen.add(key)
        rows.append({"shirt_number": shirt, "name_raw": name, "position_group": current_pos})
    return rows


def _infer_schedule_date_from_context(text: str, season: str) -> str | None:
    m = re.search(r"(20\d{2}-\d{2}-\d{2})", text)
    if m:
        return m.group(1)
    m = re.search(r"(\d{2}/\d{2}/20\d{2})", text)
    if m:
        return datetime.strptime(m.group(1), "%d/%m/%Y").date().isoformat()
    m = re.search(r"(?:lunes|martes|mi[eé]rcoles|jueves|viernes|s[aá]bado|domingo)?\s*(\d{2})/(\d{2})(?!/\d{4})", text, flags=re.I)
    if not m:
        return None
    day, month = int(m.group(1)), int(m.group(2))
    start_year = int(season.split("-")[0])
    year = start_year if month >= 7 else start_year + 1
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def build_schedule_context_map(html: str, season: str) -> dict[str, dict[str, Any]]:
    soup = BeautifulSoup(html, "html.parser")
    out: dict[str, dict[str, Any]] = {}
    match_pat = re.compile(rf"/equipos/athletic-club/{re.escape(season)}/[^/]+/partidos/[^/]+/(\d+_\d+)/?")
    for a in soup.find_all("a", href=True):
        href = urljoin(OFFICIAL_BASE, a.get("href", ""))
        mm = match_pat.search(urlparse(href).path)
        if not mm:
            continue
        match_id = mm.group(1)
        best_text = a.get_text(" ", strip=True)
        node = a
        for _ in range(8):
            node = node.parent
            if node is None:
                break
            txt = re.sub(r"\s+", " ", node.get_text(" ", strip=True))
            if _infer_schedule_date_from_context(txt, season):
                best_text = txt
                break
        sched_date = _infer_schedule_date_from_context(best_text, season)
        ntext = norm_name(best_text)
        status = "postponed" if any(k in ntext for k in ["aplazado", "suspendido"]) else None
        round_match = re.search(r"(Jornada\s+\d+|Primera ronda|Final[^|]{0,40})", best_text, flags=re.I)
        time_match = re.search(r"(?:\d{2}/\d{2}/20\d{2}|\d{2}/\d{2})\s*(?:\||)?\s*(\d{2}:\d{2})", best_text)
        cur = out.get(match_id, {})
        out[match_id] = {
            "date": sched_date or cur.get("date"),
            "status": status or cur.get("status"),
            "round_label": round_match.group(1).strip() if round_match else cur.get("round_label"),
            "time_local": time_match.group(1) if time_match else cur.get("time_local"),
        }
    return out

def parse_official_match_meta(url: str, html: str) -> dict[str, Any]:
    lines = clean_lines_from_html(html)
    text = "\n".join(lines)
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find("h1")
    title = h1.get_text(" ", strip=True) if h1 else None
    match_id = re.search(r"/(\d+_\d+)/?", url)
    comp = re.search(rf"/{re.escape(SEASON_DEFAULT)}/([^/]+)/partidos/", url)
    date_match = re.search(r"(?:lunes|martes|miércoles|miercoles|jueves|viernes|sábado|sabado|domingo)?\s*(\d{2}/\d{2}/\d{4})\s+(\d{2}:\d{2})", text, flags=re.I)
    location_match = re.search(r"Ubicaci[oó]n\s+([^\n]+)", text, flags=re.I)
    home, away = None, None
    if title and " - " in title:
        home, away = [x.strip() for x in title.split(" - ", 1)]

    round_label = None
    for line in lines:
        if re.match(r"^(Jornada\s+\d+|Final\b|Primera ronda\b)", line, re.I):
            round_label = line
            break

    score_home = score_away = None
    # En páginas acabadas, los dos enteros aparecen junto a los equipos, pero no dependemos de ello.
    return {
        "official_match_id": match_id.group(1) if match_id else None,
        "date": datetime.strptime(date_match.group(1), "%d/%m/%Y").date().isoformat() if date_match else None,
        "time_local": date_match.group(2) if date_match else None,
        "competition": comp.group(1) if comp else None,
        "round_label": round_label,
        "home_team": home,
        "away_team": away,
        "venue": location_match.group(1).strip() if location_match else None,
        "home_score": score_home,
        "away_score": score_away,
        "official_url": url,
        "source": "athletic_official",
    }


def _find_athletic_lineup_block(lines: list[str]) -> tuple[int, int] | None:
    candidates: list[tuple[int, int]] = []
    for i, line in enumerate(lines):
        if norm_name(line) != "entrenador":
            continue
        coach_window = " ".join(lines[i + 1:min(i + 8, len(lines))])
        if "edin terzic" not in norm_name(coach_window):
            continue
        si = None
        ti = None
        for j in range(i - 1, max(-1, i - 120), -1):
            if si is None and norm_name(lines[j]) == "suplentes":
                si = j
                continue
            if si is not None and norm_name(lines[j]) == "titulares":
                ti = j
                break
        if ti is not None and si is not None:
            candidates.append((ti, i + 1))
    if candidates:
        return candidates[-1]

    for i, line in enumerate(lines):
        if norm_name(line) != "athletic club":
            continue
        for j in range(i + 1, min(i + 30, len(lines))):
            if norm_name(lines[j]) == "titulares":
                end = len(lines)
                for k in range(j + 1, min(j + 200, len(lines))):
                    if norm_name(lines[k]) == "entrenador":
                        end = k + 1
                        break
                candidates.append((j, end))
                break
    return candidates[-1] if candidates else None


def _minute_num(token: str | None) -> int | None:
    if not token:
        return None
    m = re.search(r"(\d{1,3})", token)
    return int(m.group(1)) if m else None


def _read_minute_token(section: list[str], idx: int) -> tuple[int | None, int]:
    if idx >= len(section):
        return None, 0
    tok = section[idx].strip()
    if re.fullmatch(r"\d{1,3}[’']", tok):
        return _minute_num(tok), 1
    if re.fullmatch(r"\d{1,3}", tok) and idx + 1 < len(section) and re.fullmatch(r"[’']", section[idx + 1].strip()):
        return int(tok), 2
    return None, 0


def _valid_player_token(name: str) -> bool:
    nn = norm_name(name)
    if not nn or not re.search(r"[a-z]", nn):
        return False
    if nn in {"titulares", "suplentes", "entrenador", "local", "visitante", "athletic club"}:
        return False
    return len(name.strip()) <= 60


def _parse_player_section(section: list[str], starter: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    i = 0
    while i < len(section):
        _, consumed_minute = _read_minute_token(section, i)
        if consumed_minute:
            i += consumed_minute
            continue
        token = section[i].strip()
        if re.fullmatch(r"\d{1,2}", token) and i + 1 < len(section):
            jersey = int(token)
            name = section[i + 1].strip()
            if _valid_player_token(name):
                minute_value, consumed = _read_minute_token(section, i + 2)
                if starter:
                    minutes_played = min(minute_value, 90) if minute_value is not None else 90
                else:
                    minutes_played = max(0, 90 - minute_value) if minute_value is not None else 0
                rows.append({
                    "shirt_number": jersey,
                    "player_name_raw": name,
                    "starter": bool(starter),
                    "substitute": not starter,
                    "minute_marker": minute_value,
                    "minutes_played": minutes_played,
                    "played": bool(starter or minute_value is not None),
                })
                i += 2 + consumed
                continue
        i += 1
    return rows


def parse_official_athletic_lineup(html: str) -> list[dict[str, Any]]:
    lines = clean_lines_from_html(html)
    block = _find_athletic_lineup_block(lines)
    if not block:
        return []
    start, end = block
    block_lines = lines[start:end]
    try:
        ti = next(i for i, x in enumerate(block_lines) if norm_name(x) == "titulares")
        si = next(i for i, x in enumerate(block_lines[ti + 1:], ti + 1) if norm_name(x) == "suplentes")
    except StopIteration:
        return []
    try:
        ei = next(i for i, x in enumerate(block_lines[si + 1:], si + 1) if norm_name(x) == "entrenador")
    except StopIteration:
        ei = len(block_lines)
    rows = _parse_player_section(block_lines[ti + 1:si], True) + _parse_player_section(block_lines[si + 1:ei], False)
    return [r for r in rows if _valid_player_token(str(r.get("player_name_raw") or ""))]

def discover_relevant_news(http: CachedRequests, start_date: date, max_pages: int = 60) -> list[dict[str, str]]:
    found: dict[str, dict[str, str]] = {}
    old_pages = 0
    for page in range(1, max_pages + 1):
        url = f"{OFFICIAL_BASE}/noticias/todas/{page}/"
        try:
            html = http.get_text(url, "official/news_archive")
        except requests.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                break
            raise
        soup = BeautifulSoup(html, "html.parser")
        dates: list[date] = []
        articles = 0
        for a in soup.find_all("a", href=True):
            href = urljoin(OFFICIAL_BASE, a["href"])
            m = re.search(r"/noticias/(20\d{2})/(\d{2})/(\d{2})/", href)
            if not m:
                continue
            articles += 1
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            dates.append(d)
            title = a.get_text(" ", strip=True)
            nt = norm_name(title)
            if any(k in nt for k in ["convocatoria", "parte medico", "lesion", "baja", "entrenamiento"]):
                found[href] = {"url": href, "date": d.isoformat(), "title_archive": title}
        if dates and min(dates) < start_date:
            old_pages += 1
        else:
            old_pages = 0
        if old_pages >= 2 or (articles == 0 and page > 3):
            break
    return sorted(found.values(), key=lambda x: (x["date"], x["url"]))


def parse_news_article(http: CachedRequests, item: dict[str, str]) -> dict[str, Any]:
    html = http.get_text(item["url"], "official/news_articles")
    soup = BeautifulSoup(html, "html.parser")
    h1 = soup.find("h1")
    title = h1.get_text(" ", strip=True) if h1 else item.get("title_archive")
    lines = clean_lines_from_html(html)
    return {"date": item["date"], "title": title, "url": item["url"], "text": "\n".join(lines)}


def extract_callup_players(article: dict[str, Any]) -> list[str]:
    text = article.get("text") or ""
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    for i, line in enumerate(lines):
        if norm_name(line) in {"convocatoria athletic club", "convocatoria del athletic club"}:
            if i + 1 < len(lines):
                body = lines[i + 1]
                body = body.rstrip(".")
                # Convocatorias españolas: última conjunción "e/y".
                body = re.sub(r"\s+(?:y|e)\s+([^,]+)$", r", \1", body, flags=re.I)
                return [p.strip(" .") for p in body.split(",") if 1 < len(p.strip()) < 60]
    # Fallback multiline.
    m = re.search(r"Convocatoria(?: del)? Athletic Club\s*:\s*\n?([^\n]+)", text, flags=re.I)
    if m:
        body = re.sub(r"\s+(?:y|e)\s+([^,]+)$", r", \1", m.group(1).rstrip("."), flags=re.I)
        return [p.strip(" .") for p in body.split(",") if 1 < len(p.strip()) < 60]
    return []


def extract_medical_players(title: str) -> list[str]:
    m = re.search(r"Parte m[eé]dico de\s+(.+)$", title or "", flags=re.I)
    if not m:
        return []
    body = m.group(1).strip().rstrip(".")
    body = re.sub(r"\s+(?:y|e)\s+", ", ", body, flags=re.I)
    return [x.strip() for x in body.split(",") if x.strip()]


def extract_medical_player(title: str) -> str | None:
    players = extract_medical_players(title)
    return players[0] if players else None


def build_current_snapshot(squad: pd.DataFrame, matches: pd.DataFrame, player_matches: pd.DataFrame,
                           callups: pd.DataFrame, medical: pd.DataFrame) -> pd.DataFrame:
    if squad.empty:
        return pd.DataFrame()
    today = pd.Timestamp.now().normalize()
    md = matches.copy()
    md["date_dt"] = pd.to_datetime(md["date"], errors="coerce")
    future = md[md["date_dt"] >= today].sort_values("date_dt")
    next_match = future.iloc[0] if not future.empty else None
    rows: list[dict[str, Any]] = []
    for _, p in squad.iterrows():
        pname = str(p.get("name") or "")
        row = p.to_dict()
        row.update({
            "next_match_date": next_match.get("date") if next_match is not None else None,
            "next_opponent": next_match.get("opponent") if next_match is not None else None,
            "last_match_date": None,
            "last_match_starter": None,
            "last_match_minutes": None,
            "days_since_last_match": None,
            "last_callup_date": None,
            "called_up_for_next_match": False,
            "latest_medical_date": None,
            "latest_medical_title": None,
            "medical_report_age_days": None,
        })
        if not player_matches.empty:
            pm = player_matches[player_matches["player_name"].fillna("").map(norm_name) == norm_name(pname)].copy()
            if not pm.empty:
                pm["date_dt"] = pd.to_datetime(pm["date"], errors="coerce")
                pm = pm[pm["date_dt"] <= today].sort_values("date_dt")
                if not pm.empty:
                    last = pm.iloc[-1]
                    row["last_match_date"] = last.get("date")
                    row["last_match_starter"] = last.get("starter")
                    row["last_match_minutes"] = last.get("minutes_played")
                    if pd.notna(last.get("date_dt")):
                        row["days_since_last_match"] = int((today - last["date_dt"].normalize()).days)
        if not callups.empty:
            pc = callups[callups["player_name"].fillna("").map(norm_name) == norm_name(pname)].copy()
            if not pc.empty:
                pc["article_date_dt"] = pd.to_datetime(pc["article_date"], errors="coerce")
                pc = pc.sort_values("article_date_dt")
                row["last_callup_date"] = pc.iloc[-1].get("article_date")
                if next_match is not None:
                    row["called_up_for_next_match"] = bool((pc.get("match_date", pd.Series(dtype=str)).astype(str) == str(next_match.get("date"))).any())
        if not medical.empty:
            mm = medical[medical["player_name_canonical"].fillna("").map(norm_name) == norm_name(pname)].copy()
            if not mm.empty:
                mm = mm.sort_values("date")
                last = mm.iloc[-1]
                row["latest_medical_date"] = last.get("date")
                row["latest_medical_title"] = last.get("title")
                d = pd.to_datetime(last.get("date"), errors="coerce")
                if pd.notna(d):
                    row["medical_report_age_days"] = int((today - d.normalize()).days)
        rows.append(row)
    return pd.DataFrame(rows)


def attach_callups_to_matches(callups: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    if callups.empty or matches.empty:
        return callups
    out = callups.copy()
    out["match_date"] = None
    out["official_match_id"] = None
    out["opponent"] = None
    md = matches.copy()
    md["date_dt"] = pd.to_datetime(md["date"], errors="coerce")
    for idx, row in out.iterrows():
        d = pd.to_datetime(row.get("article_date"), errors="coerce")
        if pd.isna(d):
            continue
        cand = md[(md["date_dt"] >= d) & (md["date_dt"] <= d + pd.Timedelta(days=2))].sort_values("date_dt")
        if cand.empty:
            continue
        m = cand.iloc[0]
        out.at[idx, "match_date"] = m.get("date")
        out.at[idx, "official_match_id"] = m.get("official_match_id")
        out.at[idx, "opponent"] = m.get("opponent")
    return out


def run(args: argparse.Namespace) -> None:
    out_dir = Path(args.output).resolve()
    raw_dir = out_dir / "raw"
    processed_dir = out_dir / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(out_dir / "collector.log", encoding="utf-8")],
    )
    log = logging.getLogger("athletic-xi")
    warnings: list[WarningRow] = []
    start_date = dtparser.parse(args.start_date).date()
    http = CachedRequests(raw_dir, refresh=args.refresh, sleep_seconds=args.sleep)

    match_rows: list[dict[str, Any]] = []
    player_rows: list[dict[str, Any]] = []

    log.info("Abriendo web oficial con Chromium para calendario, plantilla y alineaciones...")
    with RenderedBrowser(raw_dir, refresh=args.refresh, headless=not args.show_browser) as browser:
        # Plantilla actual
        try:
            squad_html = browser.get_html(official_squad_url(args.season), f"official/{args.season}/squad")
            squad_rows = parse_squad(squad_html)
        except Exception as exc:
            squad_rows = []
            warnings.append(WarningRow("official_squad", args.season, repr(exc)))
        raw_squad_names = [r["name_raw"] for r in squad_rows]
        squad_names = [canonical_player_name(n, raw_squad_names) for n in raw_squad_names]
        for row, cname in zip(squad_rows, squad_names):
            row["name"] = cname
            row["source"] = "athletic_official"
        squad_df = save_df(squad_rows, processed_dir / "squad.csv", ["position_group", "shirt_number"])

        # Partidos
        try:
            schedule_html, _schedule_hrefs = browser.get_links(official_schedule_url(args.season), f"official/{args.season}/schedule")
            urls = discover_official_match_pages(browser, args.season)
            schedule_context = build_schedule_context_map(schedule_html, args.season)
        except Exception as exc:
            urls = []
            schedule_context = {}
            warnings.append(WarningRow("official_schedule", args.season, repr(exc)))
        log.info("Partidos descubiertos en calendario: %d", len(urls))

        for url in tqdm(urls, desc="Partidos oficiales"):
            try:
                html = browser.get_html(url, f"official/{args.season}/matches")
                meta = parse_official_match_meta(url, html)
                ctx = schedule_context.get(str(meta.get("official_match_id")), {})
                for key in ("date", "time_local", "round_label"):
                    if ctx.get(key):
                        meta[key] = ctx[key]
                meta["status"] = ctx.get("status") or ("scheduled" if meta.get("date") and meta["date"] >= date.today().isoformat() else "finished")
                exc_match = MATCH_EXCEPTIONS.get(str(meta.get("official_match_id")), {})
                if exc_match.get("status"):
                    meta["status"] = exc_match["status"]
                if meta.get("date") and meta["date"] < start_date.isoformat():
                    continue
                home = meta.get("home_team")
                away = meta.get("away_team")
                meta["athletic_side"] = "home" if norm_name(str(home or "")) == norm_name(ATHLETIC_NAME) else "away"
                meta["opponent"] = away if meta["athletic_side"] == "home" else home
                match_rows.append(meta)

                # Intentamos leer el XI. En algunos partidos (especialmente suspendidos)
                # la alineación solo aparece en la pestaña /alineaciones/.
                lineup = parse_official_athletic_lineup(html)
                should_try_lineup = bool(meta.get("date") and meta["date"] <= date.today().isoformat()) or meta.get("status") in {"postponed", "abandoned"}
                if should_try_lineup and not lineup:
                    try:
                        lineup_url = url.rstrip("/") + "/alineaciones/"
                        lineup_html = browser.get_html(lineup_url, f"official/{args.season}/lineups", wait_ms=2600)
                        lineup = parse_official_athletic_lineup(lineup_html)
                    except Exception as exc:
                        warnings.append(WarningRow("official_lineup_fallback", meta.get("official_match_id") or url, repr(exc)))
                if should_try_lineup and not lineup:
                    lineup = fallback_lineup(str(meta.get("official_match_id")))
                    if lineup:
                        warnings.append(WarningRow("official_lineup_exception", meta.get("official_match_id") or url, "Aplicado fallback histórico explícito con fuente oficial"))
                if should_try_lineup and not lineup:
                    warnings.append(WarningRow("official_lineup_parse", meta.get("official_match_id") or url, "No se detectó bloque Athletic/Titulares ni en /alineaciones/"))
                starter_count = sum(1 for p in lineup if p.get("starter"))
                if lineup and starter_count != 11:
                    warnings.append(WarningRow("lineup_validation", meta.get("official_match_id") or url, f"Titulares detectados: {starter_count}, esperado: 11"))
                for p in lineup:
                    raw_name = p.pop("player_name_raw")
                    exc_match = MATCH_EXCEPTIONS.get(str(meta.get("official_match_id")), {})
                    if exc_match.get("played_minutes") is not None and meta.get("status") == "abandoned":
                        p["played"] = bool(p.get("starter"))
                        p["minutes_played"] = int(exc_match.get("played_minutes", 0)) if p.get("starter") else 0
                        p["minute_marker"] = None
                    elif meta.get("status") == "postponed":
                        p["played"] = False
                        p["minutes_played"] = 0
                        p["minute_marker"] = None
                    p.update({
                        "official_match_id": meta.get("official_match_id"),
                        "date": meta.get("date"),
                        "competition": meta.get("competition"),
                        "opponent": meta.get("opponent"),
                        "athletic_side": meta.get("athletic_side"),
                        "player_name": canonical_player_name(raw_name, squad_names),
                        "player_name_page": raw_name,
                        "source": "athletic_official",
                        "official_url": url,
                    })
                    player_rows.append(p)
            except Exception as exc:
                warnings.append(WarningRow("official_match", url, repr(exc)))

    matches_df = save_df(match_rows, processed_dir / "matches.csv", ["date", "official_match_id"])
    if not matches_df.empty:
        matches_df["date_dt"] = pd.to_datetime(matches_df["date"], errors="coerce")
        matches_df["finished"] = (matches_df["status"].fillna("") == "finished") & matches_df["date_dt"].notna() & (matches_df["date_dt"] < pd.Timestamp.now().normalize())
        matches_df = matches_df.drop(columns=["date_dt"])
        matches_df.to_csv(processed_dir / "matches.csv", index=False, encoding="utf-8-sig")

    player_matches_df = save_df(player_rows, processed_dir / "player_matches.csv", ["date", "starter", "player_name"])

    # Noticias oficiales: convocatorias, lesiones, bajas.
    log.info("Leyendo hemeroteca oficial...")
    try:
        news_items = discover_relevant_news(http, start_date, max_pages=args.news_pages)
    except Exception as exc:
        news_items = []
        warnings.append(WarningRow("news_archive", args.season, repr(exc)))

    news_rows: list[dict[str, Any]] = []
    callup_rows: list[dict[str, Any]] = []
    medical_rows: list[dict[str, Any]] = []
    for item in tqdm(news_items, desc="Noticias oficiales"):
        try:
            article = parse_news_article(http, item)
            news_rows.append(article)
            nt = norm_name(article.get("title") or "")
            if "convocatoria" in nt:
                players = extract_callup_players(article)
                if not players:
                    warnings.append(WarningRow("callup_parse", article["url"], "No se extrajo la lista de jugadores"))
                for p in players:
                    callup_rows.append({
                        "article_date": article["date"],
                        "article_title": article["title"],
                        "article_url": article["url"],
                        "player_name_raw": p,
                        "player_name": canonical_player_name(p, squad_df.get("name", pd.Series(dtype=str)).dropna().astype(str).tolist()),
                        "source": "athletic_official",
                    })
            if any(k in nt for k in ["parte medico", "lesion", "baja"]):
                med_players = extract_medical_players(article.get("title") or "") or [None]
                for p in med_players:
                    medical_rows.append({
                        "date": article["date"],
                        "title": article["title"],
                        "url": article["url"],
                        "player_name_raw": p,
                        "player_name_canonical": canonical_player_name(p, squad_df.get("name", pd.Series(dtype=str)).dropna().astype(str).tolist()) if p else None,
                        "text": article["text"],
                        "source": "athletic_official",
                    })
        except Exception as exc:
            warnings.append(WarningRow("news_article", item["url"], repr(exc)))

    save_df(news_rows, processed_dir / "relevant_news.csv", ["date", "title"])
    medical_df = save_df(medical_rows, processed_dir / "medical_reports.csv", ["date", "title"])
    callups_df = pd.DataFrame(callup_rows)
    if not callups_df.empty:
        callups_df = attach_callups_to_matches(callups_df, matches_df)
        callups_df = callups_df.sort_values(["article_date", "player_name"], kind="stable")
    callups_df.to_csv(processed_dir / "callups.csv", index=False, encoding="utf-8-sig")

    validation_rows: list[dict[str, Any]] = []
    if not matches_df.empty:
        for _, mr in matches_df.sort_values("date").iterrows():
            mid = mr.get("official_match_id")
            pp = player_matches_df[player_matches_df["official_match_id"].astype(str) == str(mid)] if not player_matches_df.empty else pd.DataFrame()
            starters = int(pp["starter"].fillna(False).astype(bool).sum()) if not pp.empty else 0
            duplicate_players = int(pp.duplicated(["player_name"]).sum()) if not pp.empty else 0
            status = mr.get("status")
            should_have_lineup = bool(mr.get("date") and str(mr.get("date")) < date.today().isoformat()) or status in {"postponed", "abandoned"}
            passed = (not should_have_lineup) or starters == 11
            validation_rows.append({
                "official_match_id": mid,
                "date": mr.get("date"),
                "opponent": mr.get("opponent"),
                "competition": mr.get("competition"),
                "status": status,
                "starter_count": starters,
                "player_rows": int(len(pp)),
                "duplicate_players": duplicate_players,
                "passed": bool(passed and duplicate_players == 0),
            })
    validation_df = save_df(validation_rows, processed_dir / "validation_report.csv", ["date", "official_match_id"])

    snapshot_df = build_current_snapshot(squad_df, matches_df, player_matches_df, callups_df, medical_df)
    snapshot_df.to_csv(processed_dir / "current_snapshot.csv", index=False, encoding="utf-8-sig")

    warning_rows = [asdict(w) for w in warnings]
    save_df(warning_rows, processed_dir / "parse_warnings.csv", ["stage", "key"])

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "collector_version": "4.0-official-playwright-lineup-fallback",
        "start_date": start_date.isoformat(),
        "season": args.season,
        "counts": {
            "matches": int(len(matches_df)),
            "player_matches": int(len(player_matches_df)),
            "squad": int(len(squad_df)),
            "callup_rows": int(len(callups_df)),
            "medical_reports": int(len(medical_df)),
            "warnings": int(len(warnings)),
            "validation_failed": int((~validation_df["passed"].astype(bool)).sum()) if not validation_df.empty else 0,
        },
        "files": [p.name for p in sorted(processed_dir.glob("*.csv"))],
    }
    (processed_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== RESUMEN ===")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print(f"\nDatos procesados: {processed_dir}")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Recolector Athletic Club / Edin Terzić - web oficial")
    p.add_argument("--output", default="data", help="Carpeta de salida")
    p.add_argument("--start-date", default=START_DATE_DEFAULT, help="Fecha inicial YYYY-MM-DD")
    p.add_argument("--season", default=SEASON_DEFAULT, help="Temporada, ej. 2026-27")
    p.add_argument("--refresh", action="store_true", help="Ignora caché y vuelve a descargar")
    p.add_argument("--sleep", type=float, default=0.25, help="Pausa para páginas estáticas")
    p.add_argument("--news-pages", type=int, default=60, help="Máximo de páginas de hemeroteca")
    p.add_argument("--show-browser", action="store_true", help="Muestra Chromium mientras recoge datos")
    return p


if __name__ == "__main__":
    run(build_arg_parser().parse_args())
