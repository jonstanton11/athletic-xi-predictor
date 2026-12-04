from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd


def norm_name(value: str) -> str:
    value = "".join(c for c in unicodedata.normalize("NFKD", str(value or "")) if not unicodedata.combining(c))
    value = value.lower().replace("’", "'")
    value = re.sub(r"[^a-z0-9 ]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def valid_player_name(value: str) -> bool:
    n = norm_name(value)
    return bool(n and re.search(r"[a-z]", n) and not re.fullmatch(r"\d+", n))


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() and path.stat().st_size > 5 else pd.DataFrame()


def as_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().map({"true": True, "false": False, "1": True, "0": False}).fillna(False).astype(bool)


def load_processed(processed: Path):
    matches = read_csv(processed / "matches.csv")
    pm = read_csv(processed / "player_matches.csv")
    squad = read_csv(processed / "squad.csv")
    callups = read_csv(processed / "callups.csv")
    medical = read_csv(processed / "medical_reports.csv")
    validation = read_csv(processed / "validation_report.csv")

    if matches.empty or pm.empty:
        raise SystemExit("Faltan matches.csv o player_matches.csv con datos.")

    matches["date_dt"] = pd.to_datetime(matches["date"], errors="coerce")
    matches["round_num"] = pd.to_numeric(matches.get("round_label", pd.Series(index=matches.index, dtype=str)).astype(str).str.extract(r"(\d+)")[0], errors="coerce")

    pm = pm[pm["player_name"].map(valid_player_name)].copy()
    pm["date_dt"] = pd.to_datetime(pm["date"], errors="coerce")
    pm["player_key"] = pm["player_name"].map(norm_name)
    pm["starter"] = as_bool(pm["starter"])
    pm["played"] = as_bool(pm["played"])
    pm["minutes_played"] = pd.to_numeric(pm.get("minutes_played", 0), errors="coerce").fillna(0.0)
    pm = pm.sort_values(["date_dt", "starter"], ascending=[True, False]).drop_duplicates(["official_match_id", "player_key"], keep="first")

    if not squad.empty:
        squad = squad[squad["name"].map(valid_player_name)].copy()
        squad["player_key"] = squad["name"].map(norm_name)
        squad = squad.drop_duplicates("player_key")

    if not callups.empty:
        callups = callups[callups["player_name"].map(valid_player_name)].copy()
        callups["player_key"] = callups["player_name"].map(norm_name)
        callups["match_date_dt"] = pd.to_datetime(callups.get("match_date"), errors="coerce")
        callups = callups.drop_duplicates(["official_match_id", "player_key"])

    if not medical.empty and "player_name_canonical" in medical:
        medical = medical[medical["player_name_canonical"].fillna("").map(valid_player_name)].copy()
        medical["player_key"] = medical["player_name_canonical"].map(norm_name)
        medical["date_dt"] = pd.to_datetime(medical["date"], errors="coerce")

    if validation.empty:
        rows = []
        for mid, grp in pm.groupby("official_match_id"):
            rows.append({"official_match_id": mid, "passed": int(grp["starter"].sum()) == 11})
        validation = pd.DataFrame(rows)

    valid_ids = set(validation.loc[validation["passed"].astype(str).str.lower().isin(["true", "1"]), "official_match_id"].astype(str))
    actual_counts = pm.groupby("official_match_id")["starter"].sum()
    valid_ids |= set(actual_counts[actual_counts == 11].index.astype(str))

    return matches, pm, squad, callups, medical, validation, valid_ids


def build_dataset(processed: Path, output: Path, status_overrides_path: Path | None = None) -> pd.DataFrame:
    matches, pm, squad, callups, medical, validation, valid_ids = load_processed(processed)

    opponent_context = read_csv(processed / "opponent_context.csv")
    context_by_match: dict[str, dict] = {}
    if not opponent_context.empty and "official_match_id" in opponent_context:
        opponent_context["official_match_id"] = opponent_context["official_match_id"].astype(str)
        context_by_match = {str(r["official_match_id"]): r.to_dict() for _, r in opponent_context.iterrows()}

    status_overrides = pd.DataFrame()
    if status_overrides_path and status_overrides_path.exists() and status_overrides_path.stat().st_size > 5:
        status_overrides = pd.read_csv(status_overrides_path)
        if not status_overrides.empty:
            status_overrides["date_dt"] = pd.to_datetime(status_overrides.get("date"), errors="coerce")
            status_overrides["player_key"] = status_overrides.get("player_name", pd.Series(dtype=str)).map(norm_name)
            status_overrides["status"] = status_overrides.get("status", "").astype(str).str.lower().str.strip()

    pos_map: dict[str, str] = {}
    name_map: dict[str, str] = {}
    if not squad.empty:
        pos_map = dict(zip(squad["player_key"], squad["position_group"]))
        name_map.update(dict(zip(squad["player_key"], squad["name"])))
    for _, r in pm[["player_key", "player_name"]].drop_duplicates().iterrows():
        name_map.setdefault(r["player_key"], r["player_name"])
    if not callups.empty:
        for _, r in callups[["player_key", "player_name"]].drop_duplicates().iterrows():
            name_map.setdefault(r["player_key"], r["player_name"])

    current_squad_keys = set(squad["player_key"]) if not squad.empty else set()
    matches = matches.sort_values(["date_dt", "official_match_id"], kind="stable").reset_index(drop=True)

    # Eventos en los que conocemos el XI elegido por Terzic. Incluye un partido suspendido
    # si el XI fue publicado; ese evento cuenta para decisiones, pero no para carga de minutos.
    selection_events: list[dict] = []
    for _, m in matches.iterrows():
        mid = str(m["official_match_id"])
        pp = pm[pm["official_match_id"].astype(str) == mid]
        if mid in valid_ids and int(pp["starter"].sum()) == 11:
            selection_events.append({
                "official_match_id": mid,
                "date_dt": m["date_dt"],
                "competition": m.get("competition"),
                "status": m.get("status"),
            })
    events = pd.DataFrame(selection_events)
    if not events.empty:
        events = events.sort_values(["date_dt", "official_match_id"]).reset_index(drop=True)

    callup_event_ids: list[str] = []
    if not callups.empty and "official_match_id" in callups:
        callup_event_ids = (
            callups[["official_match_id", "match_date_dt"]]
            .dropna(subset=["match_date_dt"])
            .drop_duplicates("official_match_id")
            .sort_values("match_date_dt")["official_match_id"].astype(str).tolist()
        )

    context_cols = [
        "ath_table_position", "opp_table_position", "table_position_diff", "ath_elo", "opp_elo",
        "elo_diff_ath_minus_opp", "ath_played", "ath_points", "ath_ppg", "ath_gf_pg", "ath_ga_pg",
        "ath_gd_pg", "ath_form5_ppg", "ath_form5_gf_pg", "ath_form5_ga_pg", "ath_venue_ppg",
        "ath_days_rest", "opp_played", "opp_points", "opp_ppg", "opp_gf_pg", "opp_ga_pg",
        "opp_gd_pg", "opp_form5_ppg", "opp_form5_gf_pg", "opp_form5_ga_pg", "opp_venue_ppg",
        "opp_days_rest", "opp_shots_for5", "opp_shots_against5", "opp_sot_for5", "opp_sot_against5"
    ]

    rows: list[dict] = []
    prior_finished_dates: list[pd.Timestamp] = []

    for match_order, (_, m) in enumerate(matches.iterrows(), start=1):
        mid = str(m["official_match_id"])
        match_date = m["date_dt"]
        if pd.isna(match_date):
            continue

        this_pm = pm[pm["official_match_id"].astype(str) == mid].copy()
        this_call = callups[callups["official_match_id"].astype(str) == mid].copy() if not callups.empty and "official_match_id" in callups else pd.DataFrame()
        callup_available = not this_call.empty
        ctx = context_by_match.get(mid, {})

        # Universo realista: plantilla actual + cualquier jugador que aparezca en la convocatoria
        # o ficha de ese partido (útil para canteranos). Así el backtest no conoce de antemano
        # quién terminó en el banquillo.
        candidate_keys = set(current_squad_keys) | set(this_pm.get("player_key", pd.Series(dtype=str)))
        if callup_available:
            candidate_keys |= set(this_call["player_key"])

        target_available = mid in valid_ids and int(this_pm["starter"].sum()) == 11

        previous_finished = max([d for d in prior_finished_dates if d < match_date], default=pd.NaT)
        team_days_rest = (match_date.normalize() - previous_finished.normalize()).days if pd.notna(previous_finished) else np.nan

        prior_events = events[events["date_dt"] < match_date] if not events.empty else pd.DataFrame()
        prev_event_id = str(prior_events.iloc[-1]["official_match_id"]) if not prior_events.empty else None
        prev_event_pm = pm[pm["official_match_id"].astype(str) == prev_event_id] if prev_event_id else pd.DataFrame()
        official_events = prior_events[prior_events["competition"] != "amistoso"] if not prior_events.empty else pd.DataFrame()

        for key in sorted(candidate_keys):
            history = pm[(pm["player_key"] == key) & (pm["date_dt"] < match_date)].sort_values("date_dt")
            h3 = history.tail(3)
            h5 = history.tail(5)
            h7d = history[history["date_dt"] >= match_date - pd.Timedelta(days=7)]
            h14d = history[history["date_dt"] >= match_date - pd.Timedelta(days=14)]
            last = history.iloc[-1] if not history.empty else None

            called_current = int((this_call["player_key"] == key).any()) if callup_available else 0
            player_med = medical[(medical["player_key"] == key) & (medical["date_dt"] < match_date)] if not medical.empty and "player_key" in medical else pd.DataFrame()
            med14 = int((player_med["date_dt"] >= match_date - pd.Timedelta(days=14)).sum()) if not player_med.empty else 0
            med30 = int((player_med["date_dt"] >= match_date - pd.Timedelta(days=30)).sum()) if not player_med.empty else 0
            last_medical_date = player_med["date_dt"].max() if not player_med.empty else pd.NaT

            player_calls = callups[(callups["player_key"] == key) & (callups["match_date_dt"] < match_date)].sort_values("match_date_dt") if not callups.empty else pd.DataFrame()
            last_callup_date = player_calls["match_date_dt"].max() if not player_calls.empty else pd.NaT
            prior_callup_events = []
            if not callups.empty and callup_event_ids:
                dated = callups[["official_match_id", "match_date_dt"]].drop_duplicates("official_match_id")
                prior_callup_events = dated.loc[dated["match_date_dt"] < match_date, "official_match_id"].astype(str).tolist()
            callup_flags = []
            for cmid in prior_callup_events[-5:]:
                callup_flags.append(int(((callups["official_match_id"].astype(str) == cmid) & (callups["player_key"] == key)).any()))
            called_up_prev_event = int(callup_flags[-1]) if callup_flags else 0
            prev_callup_event_date = pd.NaT
            if prior_callup_events and not callups.empty:
                last_call_mid = str(prior_callup_events[-1])
                dd = callups.loc[callups["official_match_id"].astype(str) == last_call_mid, "match_date_dt"]
                if not dd.empty:
                    prev_callup_event_date = dd.max()
            days_since_prev_callup_event = (match_date.normalize() - prev_callup_event_date.normalize()).days if pd.notna(prev_callup_event_date) else np.nan

            target_row = this_pm[this_pm["player_key"] == key]
            starter_target = (int(bool(target_row.iloc[0]["starter"])) if not target_row.empty else 0) if target_available else np.nan

            prev_row = prev_event_pm[prev_event_pm["player_key"] == key] if not prev_event_pm.empty else pd.DataFrame()
            prev_team_squad = int(not prev_row.empty)
            starter_prev_team = int(bool(prev_row.iloc[0]["starter"])) if prev_team_squad else 0
            played_prev_team = int(bool(prev_row.iloc[0]["played"])) if prev_team_squad else 0
            minutes_prev_team = float(prev_row.iloc[0]["minutes_played"]) if prev_team_squad else 0.0

            all_flags: list[int] = []
            if not prior_events.empty:
                for event_mid in prior_events["official_match_id"].astype(str):
                    rr = pm[(pm["official_match_id"].astype(str) == event_mid) & (pm["player_key"] == key)]
                    all_flags.append(int((not rr.empty) and bool(rr.iloc[0]["starter"])))

            official_flags: list[int] = []
            if not official_events.empty:
                for event_mid in official_events["official_match_id"].astype(str):
                    rr = pm[(pm["official_match_id"].astype(str) == event_mid) & (pm["player_key"] == key)]
                    official_flags.append(int((not rr.empty) and bool(rr.iloc[0]["starter"])))

            last_selected_date = history["date_dt"].max() if not history.empty else pd.NaT
            played_hist = history[history["played"]]
            last_played_date = played_hist["date_dt"].max() if not played_hist.empty else pd.NaT
            availability_dates = [d for d in [last_selected_date, last_callup_date] if pd.notna(d)]
            last_availability_evidence = max(availability_dates) if availability_dates else pd.NaT
            unresolved_medical = int(pd.notna(last_medical_date) and (pd.isna(last_availability_evidence) or last_medical_date > last_availability_evidence))
            days_since_medical = (match_date.normalize() - last_medical_date.normalize()).days if pd.notna(last_medical_date) else np.nan
            days_since_callup = (match_date.normalize() - last_callup_date.normalize()).days if pd.notna(last_callup_date) else np.nan

            override_status = "none"
            override_score = 1.0
            override_confidence = 0.0
            if not status_overrides.empty:
                ov = status_overrides[(status_overrides["date_dt"].dt.normalize() == match_date.normalize()) & (status_overrides["player_key"] == key)]
                if not ov.empty:
                    rr = ov.iloc[-1]
                    override_status = str(rr.get("status", "none")).lower()
                    override_confidence = float(pd.to_numeric(rr.get("confidence", 1.0), errors="coerce") if pd.notna(rr.get("confidence", 1.0)) else 1.0)
                    status_map = {
                        "out": 0.0, "injured": 0.0, "suspended": 0.0, "unavailable": 0.0,
                        "doubt": 0.50, "doubtful": 0.50, "limited": 0.70, "returning": 0.80,
                        "available": 1.0, "fit": 1.0, "training": 1.0, "none": 1.0,
                    }
                    override_score = float(status_map.get(override_status, 1.0))

            # Contexto del rival. Las interacciones hacen que un modelo lineal pueda cambiar
            # el ranking ENTRE jugadores según el rival, no solo mover todos los logits igual.
            opp_elo = pd.to_numeric(ctx.get("opp_elo"), errors="coerce")
            ath_elo = pd.to_numeric(ctx.get("ath_elo"), errors="coerce")
            opp_ppg = pd.to_numeric(ctx.get("opp_ppg"), errors="coerce")
            opp_form = pd.to_numeric(ctx.get("opp_form5_ppg"), errors="coerce")
            elo_strength = ((opp_elo - ath_elo) / 100.0) if pd.notna(opp_elo) and pd.notna(ath_elo) else np.nan

            base = {
                "official_match_id": mid,
                "date": match_date.date().isoformat(),
                "match_order": match_order,
                "competition": m.get("competition"),
                "round_label": m.get("round_label"),
                "round_num": m.get("round_num"),
                "opponent": m.get("opponent"),
                "athletic_side": m.get("athletic_side"),
                "is_home": int(str(m.get("athletic_side")) == "home"),
                "match_status": m.get("status"),
                "is_friendly": int(str(m.get("competition")) == "amistoso"),
                "team_days_rest": team_days_rest,
                "player_name": name_map.get(key, key),
                "player_key": key,
                "position_group": pos_map.get(key, "UNK"),
                "callup_available": int(callup_available),
                "called_up_current": called_current,
                "medical_reports_14d": med14,
                "medical_reports_30d": med30,
                "days_since_medical_report": days_since_medical,
                "unresolved_medical": unresolved_medical,
                "days_since_last_callup": days_since_callup,
                "callup_rate_last3": float(np.mean(callup_flags[-3:])) if callup_flags else 0.0,
                "callup_rate_last5": float(np.mean(callup_flags[-5:])) if callup_flags else 0.0,
                "called_up_prev_event": called_up_prev_event,
                "days_since_prev_callup_event": days_since_prev_callup_event,
                "status_override": override_status,
                "availability_override_score": override_score,
                "availability_override_confidence": override_confidence,
                "history_matches": int(len(history)),
                # Historial del jugador cuando aparecio en una ficha/convocatoria.
                "starter_prev": int(bool(last["starter"])) if last is not None else 0,
                "played_prev": int(bool(last["played"])) if last is not None else 0,
                "minutes_prev": float(last["minutes_played"]) if last is not None else 0.0,
                "starts_last3": int(h3["starter"].sum()),
                "starts_last5": int(h5["starter"].sum()),
                "start_rate_last3": float(h3["starter"].mean()) if len(h3) else 0.0,
                "start_rate_last5": float(h5["starter"].mean()) if len(h5) else 0.0,
                "career_start_rate_terzic": float(history["starter"].mean()) if len(history) else 0.0,
                "minutes_last3": float(h3["minutes_played"].sum()),
                "minutes_last5": float(h5["minutes_played"].sum()),
                "minutes_7d": float(h7d["minutes_played"].sum()),
                "minutes_14d": float(h14d["minutes_played"].sum()),
                "starts_7d": int(h7d["starter"].sum()),
                "starts_14d": int(h14d["starter"].sum()),
                "days_since_last_selected": (match_date.normalize() - last_selected_date.normalize()).days if pd.notna(last_selected_date) else np.nan,
                "days_since_last_played": (match_date.normalize() - last_played_date.normalize()).days if pd.notna(last_played_date) else np.nan,
                # Variables correctas del ultimo XI del EQUIPO, incluso si el jugador estuvo ausente.
                "prev_team_squad": prev_team_squad,
                "starter_prev_team": starter_prev_team,
                "played_prev_team": played_prev_team,
                "minutes_prev_team": minutes_prev_team,
                "team_starts_last3": int(sum(all_flags[-3:])),
                "team_starts_last5": int(sum(all_flags[-5:])),
                "team_start_rate_last3": float(np.mean(all_flags[-3:])) if all_flags else 0.0,
                "team_start_rate_all": float(np.mean(all_flags)) if all_flags else 0.0,
                # Historial especifico de partidos oficiales: evita que un amistoso experimental
                # borre de golpe la jerarquia de Liga/Copa.
                "official_prior_matches": int(len(official_flags)),
                "official_starts_last3": int(sum(official_flags[-3:])),
                "official_start_rate_last3": float(np.mean(official_flags[-3:])) if official_flags else 0.0,
                "official_start_rate_all": float(np.mean(official_flags)) if official_flags else 0.0,
                "official_starter_prev_team": int(official_flags[-1]) if official_flags else 0,
                "target_available": int(target_available),
                "starter": starter_target,
            }
            for c in context_cols:
                base[c] = ctx.get(c, np.nan)
            base["rival_elo_strength"] = elo_strength
            base["rival_strength_x_official_rate"] = elo_strength * base["official_start_rate_all"] if pd.notna(elo_strength) else np.nan
            base["rival_strength_x_prev_starter"] = elo_strength * base["official_starter_prev_team"] if pd.notna(elo_strength) else np.nan
            base["rival_strength_x_minutes14"] = elo_strength * (base["minutes_14d"] / 180.0) if pd.notna(elo_strength) else np.nan
            base["rival_ppg_x_official_rate"] = float(opp_ppg) * base["official_start_rate_all"] if pd.notna(opp_ppg) else np.nan
            base["rival_form_x_recent_starter"] = float(opp_form) * base["official_starter_prev_team"] if pd.notna(opp_form) else np.nan
            rows.append(base)

        # Para descanso/carga usamos cualquier partido que realmente generó minutos, aunque
        # después fuese abandonado. Un aplazado antes del inicio no suma carga física.
        generated_load = (not this_pm.empty) and (pd.to_numeric(this_pm.get("minutes_played", 0), errors="coerce").fillna(0).sum() > 0)
        if str(m.get("status")) == "finished" or generated_load:
            prior_finished_dates.append(match_date)

    df = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"Dataset: {output}")
    print(f"Filas: {len(df)} | Partidos: {df['official_match_id'].nunique()} | Filas target: {int(df['target_available'].sum())}")
    print("Partidos con XI conocido:", df.loc[df["target_available"] == 1, "official_match_id"].nunique())
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--output", default="data/model/dataset_modelo.csv")
    ap.add_argument("--status-overrides", default="data/input/player_status_overrides.csv")
    args = ap.parse_args()
    build_dataset(Path(args.processed), Path(args.output), Path(args.status_overrides))


if __name__ == "__main__":
    main()
