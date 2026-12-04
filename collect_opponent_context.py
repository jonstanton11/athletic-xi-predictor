from __future__ import annotations

import argparse
import io
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DEFAULT_URL = "https://football-data.co.uk/mmz4281/2627/SP1.csv"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/155 Safari/537.36"}

ALIASES = {
    "athletic club": "Ath Bilbao", "athletic bilbao": "Ath Bilbao", "ath bilbao": "Ath Bilbao",
    "fc barcelona": "Barcelona", "barcelona": "Barcelona",
    "atletico de madrid": "Ath Madrid", "atletico madrid": "Ath Madrid", "ath madrid": "Ath Madrid",
    "rc celta": "Celta", "celta de vigo": "Celta", "celta": "Celta",
    "sevilla fc": "Sevilla", "sevilla": "Sevilla",
    "deportivo alaves": "Alaves", "alaves": "Alaves",
    "valencia cf": "Valencia", "valencia": "Valencia",
    "rayo vallecano": "Vallecano", "rayo vallecano de madrid": "Vallecano", "vallecano": "Vallecano",
    "elche cf": "Elche", "elche": "Elche",
    "real sociedad": "Sociedad", "real sociedad de futbol": "Sociedad",
    "real madrid": "Real Madrid", "real madrid cf": "Real Madrid",
    "real betis": "Betis", "real betis balompie": "Betis",
    "getafe cf": "Getafe", "getafe": "Getafe",
    "ca osasuna": "Osasuna", "osasuna": "Osasuna",
    "villarreal cf": "Villarreal", "villarreal": "Villarreal",
    "rcd espanyol": "Espanol", "espanyol": "Espanol", "rcd espanyol de barcelona": "Espanol",
    "levante ud": "Levante", "levante": "Levante",
    "real racing club de santander": "Santander", "racing santander": "Santander", "real racing club": "Santander",
    "malaga cf": "Malaga", "malaga": "Malaga",
    "deportivo de la coruna": "La Coruna", "deportivo": "La Coruna", "deportivo la coruna": "La Coruna",
}


def norm(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFKD", str(s or "")) if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def canonical_team(name: str, available: set[str]) -> str | None:
    n = norm(name)
    if n in ALIASES and ALIASES[n] in available:
        return ALIASES[n]
    direct = {norm(x): x for x in available}
    if n in direct:
        return direct[n]
    # Fallback conservador: coincidencia por tokens largos.
    best, score = None, 0
    nt = {t for t in n.split() if len(t) >= 4 and t not in {"club", "futbol", "football"}}
    for team in available:
        tt = {t for t in norm(team).split() if len(t) >= 4}
        s = len(nt & tt)
        if s > score:
            best, score = team, s
    return best if score >= 1 else None


def download_csv(url: str, cache: Path, refresh: bool) -> pd.DataFrame:
    cache.parent.mkdir(parents=True, exist_ok=True)
    raw: bytes | None = None
    if cache.exists() and not refresh:
        raw = cache.read_bytes()
    else:
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            r.raise_for_status()
            raw = r.content
            cache.write_bytes(raw)
        except Exception as e:
            if cache.exists():
                print(f"AVISO: no se pudo actualizar Football-Data ({e}). Uso caché local.")
                raw = cache.read_bytes()
            else:
                raise SystemExit(
                    f"No se pudo descargar {url}: {e}\n"
                    "Puedes descargar manualmente SP1.csv desde football-data.co.uk y guardarlo en "
                    f"{cache}"
                )
    last_err = None
    for enc in ("utf-8-sig", "latin1", "cp1252"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc)
        except Exception as e:
            last_err = e
    raise SystemExit(f"No se pudo leer el CSV de LaLiga: {last_err}")


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Date_dt"] = pd.to_datetime(out["Date"], dayfirst=True, errors="coerce")
    out["FTHG"] = pd.to_numeric(out.get("FTHG"), errors="coerce")
    out["FTAG"] = pd.to_numeric(out.get("FTAG"), errors="coerce")
    out = out.dropna(subset=["Date_dt", "HomeTeam", "AwayTeam"]).sort_values(["Date_dt"], kind="stable")
    return out


def team_match_rows(prior: pd.DataFrame, team: str) -> pd.DataFrame:
    rows = []
    for _, r in prior[(prior.HomeTeam == team) | (prior.AwayTeam == team)].iterrows():
        home = r.HomeTeam == team
        gf = float(r.FTHG if home else r.FTAG)
        ga = float(r.FTAG if home else r.FTHG)
        pts = 3 if gf > ga else (1 if gf == ga else 0)
        row = {"date": r.Date_dt, "home": int(home), "gf": gf, "ga": ga, "points": pts}
        if "HS" in prior.columns and "AS" in prior.columns:
            row["shots_for"] = float(pd.to_numeric(r.HS if home else r.AS, errors="coerce"))
            row["shots_against"] = float(pd.to_numeric(r.AS if home else r.HS, errors="coerce"))
        if "HST" in prior.columns and "AST" in prior.columns:
            row["sot_for"] = float(pd.to_numeric(r.HST if home else r.AST, errors="coerce"))
            row["sot_against"] = float(pd.to_numeric(r.AST if home else r.HST, errors="coerce"))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("date") if rows else pd.DataFrame()


def team_summary(prior: pd.DataFrame, team: str, next_is_home: bool) -> dict[str, float]:
    t = team_match_rows(prior, team)
    if t.empty:
        return {k: np.nan for k in [
            "played", "points", "ppg", "gf_pg", "ga_pg", "gd_pg", "form5_ppg", "form5_gf_pg",
            "form5_ga_pg", "venue_ppg", "days_rest", "shots_for5", "shots_against5", "sot_for5", "sot_against5"
        ]}
    n = len(t); last5 = t.tail(5); venue = t[t.home == int(next_is_home)]
    last_date = t.date.max()
    out = {
        "played": float(n), "points": float(t.points.sum()), "ppg": float(t.points.mean()),
        "gf_pg": float(t.gf.mean()), "ga_pg": float(t.ga.mean()), "gd_pg": float((t.gf - t.ga).mean()),
        "form5_ppg": float(last5.points.mean()), "form5_gf_pg": float(last5.gf.mean()), "form5_ga_pg": float(last5.ga.mean()),
        "venue_ppg": float(venue.points.mean()) if len(venue) else np.nan,
        "days_rest": np.nan,  # se rellena respecto a la fecha de corte
    }
    for col, key in [("shots_for", "shots_for5"), ("shots_against", "shots_against5"), ("sot_for", "sot_for5"), ("sot_against", "sot_against5")]:
        out[key] = float(last5[col].mean()) if col in last5.columns and last5[col].notna().any() else np.nan
    out["_last_date"] = last_date
    return out


def table_positions(prior: pd.DataFrame) -> dict[str, int]:
    teams = sorted(set(prior.HomeTeam) | set(prior.AwayTeam))
    rows = []
    for t in teams:
        tm = team_match_rows(prior, t)
        rows.append({"team": t, "pts": tm.points.sum(), "gd": (tm.gf - tm.ga).sum(), "gf": tm.gf.sum(), "played": len(tm)})
    tab = pd.DataFrame(rows).sort_values(["pts", "gd", "gf"], ascending=[False, False, False], kind="stable").reset_index(drop=True)
    return {r.team: i + 1 for i, r in tab.iterrows()}


def elo_ratings(prior: pd.DataFrame, k: float = 20.0, home_adv: float = 55.0) -> dict[str, float]:
    teams = sorted(set(prior.HomeTeam) | set(prior.AwayTeam))
    rating = {t: 1500.0 for t in teams}
    for _, r in prior.sort_values("Date_dt").iterrows():
        if pd.isna(r.FTHG) or pd.isna(r.FTAG):
            continue
        h, a = r.HomeTeam, r.AwayTeam
        rh, ra = rating.get(h, 1500.0), rating.get(a, 1500.0)
        exp_h = 1.0 / (1.0 + 10 ** (-(rh + home_adv - ra) / 400.0))
        actual_h = 1.0 if r.FTHG > r.FTAG else (0.5 if r.FTHG == r.FTAG else 0.0)
        delta = k * (actual_h - exp_h)
        rating[h], rating[a] = rh + delta, ra - delta
    return rating


def build_context(matches: pd.DataFrame, league: pd.DataFrame) -> pd.DataFrame:
    available = set(league.HomeTeam.dropna()) | set(league.AwayTeam.dropna())
    athletic_team = canonical_team("Athletic Club", available)
    if athletic_team is None:
        raise SystemExit(f"No encuentro Athletic en Football-Data. Equipos disponibles: {sorted(available)}")

    rows = []
    for _, m in matches.iterrows():
        if norm(m.get("competition")) not in {"liga", "laliga", "la liga"}:
            continue
        date = pd.to_datetime(m.get("date"), errors="coerce")
        if pd.isna(date):
            continue
        opp = canonical_team(m.get("opponent"), available)
        if opp is None:
            print(f"AVISO: rival sin mapear: {m.get('opponent')}")
            continue
        prior = league[(league.Date_dt < date) & league.FTHG.notna() & league.FTAG.notna()].copy()
        if prior.empty:
            continue
        pos = table_positions(prior); elo = elo_ratings(prior)
        ath_home = str(m.get("athletic_side")) == "home"
        ath = team_summary(prior, athletic_team, next_is_home=ath_home)
        op = team_summary(prior, opp, next_is_home=not ath_home)
        if "_last_date" in ath:
            ath["days_rest"] = float((date.normalize() - pd.Timestamp(ath.pop("_last_date")).normalize()).days)
        if "_last_date" in op:
            op["days_rest"] = float((date.normalize() - pd.Timestamp(op.pop("_last_date")).normalize()).days)

        row = {
            "official_match_id": str(m.get("official_match_id")), "date": date.date().isoformat(),
            "opponent_fd": opp, "athletic_fd": athletic_team,
            "ath_table_position": pos.get(athletic_team), "opp_table_position": pos.get(opp),
            "table_position_diff": (pos.get(opp, np.nan) - pos.get(athletic_team, np.nan)),
            "ath_elo": elo.get(athletic_team, 1500.0), "opp_elo": elo.get(opp, 1500.0),
            "elo_diff_ath_minus_opp": elo.get(athletic_team, 1500.0) - elo.get(opp, 1500.0),
        }
        row.update({f"ath_{k}": v for k, v in ath.items()})
        row.update({f"opp_{k}": v for k, v in op.items()})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--output", default="data/processed/opponent_context.csv")
    ap.add_argument("--cache", default="data/raw/football_data/SP1_2627.csv")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    matches = pd.read_csv(Path(args.processed) / "matches.csv")
    league = parse_dates(download_csv(args.url, Path(args.cache), args.refresh))
    ctx = build_context(matches, league)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    ctx.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Contexto rival: {args.output}")
    print(f"Partidos de Liga enriquecidos: {len(ctx)}")
    if len(ctx):
        cols = [c for c in ["date", "official_match_id", "opponent_fd", "ath_table_position", "opp_table_position", "ath_ppg", "opp_ppg", "elo_diff_ath_minus_opp"] if c in ctx]
        print(ctx[cols].tail(10).to_string(index=False))


if __name__ == "__main__":
    main()
