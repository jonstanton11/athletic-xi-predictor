from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL = ["player_key", "position_group", "competition", "athletic_side"]

# Variables que ya han demostrado ser estables con la muestra actual.
BASE_NUMERIC = [
    "is_home", "is_friendly", "team_days_rest", "callup_available", "called_up_current",
    "medical_reports_14d", "medical_reports_30d", "history_matches", "starter_prev",
    "played_prev", "minutes_prev", "starts_last3", "starts_last5", "start_rate_last3",
    "start_rate_last5", "career_start_rate_terzic", "minutes_last3", "minutes_last5",
    "minutes_7d", "minutes_14d", "starts_7d", "starts_14d", "days_since_last_selected",
    "days_since_last_played", "prev_team_squad", "starter_prev_team", "played_prev_team",
    "minutes_prev_team", "team_starts_last3", "team_starts_last5", "team_start_rate_last3",
    "team_start_rate_all", "official_prior_matches", "official_starts_last3",
    "official_start_rate_last3", "official_start_rate_all", "official_starter_prev_team",
    # Estado / convocatorias.
    "days_since_medical_report", "unresolved_medical", "days_since_last_callup",
    "callup_rate_last3", "callup_rate_last5", "called_up_prev_event",
    "days_since_prev_callup_event",
]

# Se siguen recopilando y guardando. Con la muestra actual empeoran el backtest, por lo que
# todavía NO entran en el modelo activo. Cuando haya suficiente histórico volveremos a validarlas.
OPPONENT_NUMERIC = [
    "ath_table_position", "opp_table_position", "table_position_diff", "ath_elo", "opp_elo",
    "elo_diff_ath_minus_opp", "ath_played", "ath_ppg", "ath_gf_pg", "ath_ga_pg", "ath_gd_pg",
    "ath_form5_ppg", "ath_venue_ppg", "ath_days_rest", "opp_played", "opp_ppg", "opp_gf_pg",
    "opp_ga_pg", "opp_gd_pg", "opp_form5_ppg", "opp_form5_gf_pg", "opp_form5_ga_pg",
    "opp_venue_ppg", "opp_days_rest", "opp_shots_for5", "opp_shots_against5", "opp_sot_for5",
    "opp_sot_against5", "rival_elo_strength", "rival_strength_x_official_rate",
    "rival_strength_x_prev_starter", "rival_strength_x_minutes14", "rival_ppg_x_official_rate",
    "rival_form_x_recent_starter",
]

# No activar automáticamente una capa nueva con una muestra minúscula.
MIN_OFFICIAL_MATCHES_FOR_CONTEXT_RETEST = 15
MODEL_WEIGHT = 0.40
CONTINUITY_WEIGHT = 0.60


def choose_features(dataset: pd.DataFrame) -> tuple[list[str], str, int]:
    official_known = int(
        dataset.loc[(dataset["target_available"] == 1) & (dataset["is_friendly"] == 0), "official_match_id"].nunique()
    )
    # v6 conserva el contexto rival como datos de investigación, pero lo deja fuera del score
    # hasta que podamos volver a validarlo con al menos 15 partidos oficiales.
    if official_known < MIN_OFFICIAL_MATCHES_FOR_CONTEXT_RETEST:
        return BASE_NUMERIC, "base_player_state", official_known
    # Incluso al alcanzar el umbral preferimos mantener el baseline por defecto y dejar constancia
    # de que toca revalidar antes de activar contexto. Evita cambios silenciosos del modelo.
    return BASE_NUMERIC, "base_player_state_context_ready_for_retest", official_known


def make_model(numeric: list[str]) -> Pipeline:
    num = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    cat = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([("num", num, numeric), ("cat", cat, CATEGORICAL)])
    clf = LogisticRegression(max_iter=5000, class_weight="balanced", C=0.05)
    return Pipeline([("prep", prep), ("clf", clf)])


def sample_weights(train: pd.DataFrame, test_is_friendly: int) -> np.ndarray:
    max_order = float(train["match_order"].max())
    w = np.exp(-(max_order - train["match_order"].to_numpy(dtype=float)) / 6.0)
    if int(test_is_friendly) == 0:
        w *= np.where(train["is_friendly"].to_numpy(dtype=int) == 1, 0.40, 1.0)
    return w


def continuity_raw(df: pd.DataFrame) -> np.ndarray:
    return (
        2.0 * df["official_starter_prev_team"].fillna(0).to_numpy(dtype=float)
        + 1.0 * df["official_start_rate_all"].fillna(0).to_numpy(dtype=float)
        + 0.5 * df["starter_prev_team"].fillna(0).to_numpy(dtype=float)
        + 0.5 * df["team_start_rate_last3"].fillna(0).to_numpy(dtype=float)
    )


def minmax(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    lo, hi = np.nanmin(values), np.nanmax(values)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)


def select_xi(test: pd.DataFrame, score: np.ndarray) -> np.ndarray:
    t = test.reset_index(drop=True)
    s = np.asarray(score, dtype=float).copy()

    if int(t["callup_available"].iloc[0]) == 1:
        s = np.where(t["called_up_current"].to_numpy(dtype=int) == 1, s, -1e9)

    if "availability_override_score" in t:
        av = pd.to_numeric(t["availability_override_score"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
        s = np.where(av <= 0.05, -1e9, s * (0.55 + 0.45 * av))

    if int(t["callup_available"].iloc[0]) == 0 and "unresolved_medical" in t:
        unresolved = pd.to_numeric(t["unresolved_medical"], errors="coerce").fillna(0).to_numpy(dtype=int)
        s = np.where((unresolved == 1) & (s > -1e8), s * 0.20, s)

    pred = np.zeros(len(t), dtype=int)
    official = int(t["is_friendly"].iloc[0]) == 0
    quotas = {"GK": 1, "DEF": 4, "MID": 3, "FWD": 3}

    if official:
        for pos, q in quotas.items():
            idx = np.where(t["position_group"].astype(str).to_numpy() == pos)[0]
            idx = idx[s[idx] > -1e8]
            if len(idx):
                chosen = idx[np.argsort(-s[idx])[: min(q, len(idx))]]
                pred[chosen] = 1

    need = 11 - int(pred.sum())
    if need > 0:
        remaining = np.where((pred == 0) & (s > -1e8))[0]
        chosen = remaining[np.argsort(-s[remaining])[:need]]
        pred[chosen] = 1
    return pred


def score_match(model: Pipeline, test: pd.DataFrame, numeric: list[str]) -> pd.DataFrame:
    out = test.copy().reset_index(drop=True)
    p_model = model.predict_proba(out[CATEGORICAL + numeric])[:, 1]
    c_norm = minmax(continuity_raw(out))
    final_score = MODEL_WEIGHT * p_model + CONTINUITY_WEIGHT * c_norm
    pred = select_xi(out, final_score)
    out["prob_starter_model"] = p_model
    out["continuity_score"] = c_norm
    out["final_score"] = final_score
    out["pred_top11"] = pred
    return out


def evaluate(dataset: pd.DataFrame, numeric: list[str], min_train_matches: int = 5):
    target = dataset[dataset["target_available"] == 1].copy()
    target["starter"] = target["starter"].astype(int)
    match_order = target[["official_match_id", "date", "match_order", "competition", "is_friendly"]].drop_duplicates().sort_values(["match_order", "date"])
    ids = match_order["official_match_id"].astype(str).tolist()

    results = []
    pred_rows = []
    for i in range(min_train_matches, len(ids)):
        test_id = ids[i]
        train_ids = ids[:i]
        train = target[target["official_match_id"].astype(str).isin(train_ids)].copy()
        test = target[target["official_match_id"].astype(str) == test_id].copy()
        if train.empty or test.empty or train["starter"].nunique() < 2:
            continue

        model = make_model(numeric)
        model.fit(
            train[CATEGORICAL + numeric],
            train["starter"],
            clf__sample_weight=sample_weights(train, int(test["is_friendly"].iloc[0])),
        )
        scored = score_match(model, test, numeric)
        y = scored["starter"].to_numpy(dtype=int)
        pred = scored["pred_top11"].to_numpy(dtype=int)
        hits = int(((pred == 1) & (y == 1)).sum())
        union = int(((pred == 1) | (y == 1)).sum())
        p = scored["prob_starter_model"].to_numpy(dtype=float)

        results.append({
            "official_match_id": test_id,
            "date": scored["date"].iloc[0],
            "opponent": scored["opponent"].iloc[0],
            "competition": scored["competition"].iloc[0],
            "is_friendly": int(scored["is_friendly"].iloc[0]),
            "hits_xi": hits,
            "accuracy_xi": hits / 11,
            "jaccard": hits / union if union else np.nan,
            "brier_model": brier_score_loss(y, p),
            "log_loss_model": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]),
            "train_matches": len(train_ids),
        })
        pred_rows.append(scored[[
            "official_match_id", "date", "opponent", "competition", "player_name", "position_group",
            "called_up_current", "starter", "prob_starter_model", "continuity_score", "final_score", "pred_top11",
        ]])

    return pd.DataFrame(results), (pd.concat(pred_rows, ignore_index=True) if pred_rows else pd.DataFrame())


def predict_next(dataset: pd.DataFrame, numeric: list[str]) -> pd.DataFrame:
    future = dataset[dataset["target_available"] == 0].copy()
    if future.empty:
        return pd.DataFrame()

    cols = ["official_match_id", "date", "match_order", "is_friendly", "match_status"]
    matches = future[cols].drop_duplicates().copy()
    matches["date_dt"] = pd.to_datetime(matches["date"], errors="coerce")

    # Nunca interpretar un partido aplazado/abandonado ni un partido pasado con error de parser
    # como el siguiente encuentro. El siguiente objetivo debe ser un partido realmente programado.
    today = pd.Timestamp.now().normalize()
    candidates = matches[
        (matches["date_dt"] >= today)
        & (matches["match_status"].astype(str).str.lower() == "scheduled")
    ].sort_values(["date_dt", "match_order"])

    if candidates.empty:
        # Fallback conservador para calendarios cuya fuente no exponga status.
        candidates = matches[matches["date_dt"] >= today].sort_values(["date_dt", "match_order"])
    if candidates.empty:
        return pd.DataFrame()

    next_id = str(candidates.iloc[0]["official_match_id"])
    test = future[future["official_match_id"].astype(str) == next_id].copy()
    test_date = pd.to_datetime(test["date"].iloc[0])
    train = dataset[(dataset["target_available"] == 1) & (pd.to_datetime(dataset["date"]) < test_date)].copy()
    train["starter"] = train["starter"].astype(int)
    if train.empty:
        return pd.DataFrame()

    model = make_model(numeric)
    model.fit(
        train[CATEGORICAL + numeric],
        train["starter"],
        clf__sample_weight=sample_weights(train, int(test["is_friendly"].iloc[0])),
    )
    scored = score_match(model, test, numeric)
    return scored.sort_values(["pred_top11", "final_score"], ascending=[False, False])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/model/dataset_modelo.csv")
    ap.add_argument("--output-dir", default="data/model")
    ap.add_argument("--min-train-matches", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_csv(args.dataset)
    numeric, feature_mode, official_known = choose_features(df)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    res, preds = evaluate(df, numeric, args.min_train_matches)
    res.to_csv(out / "backtest_metrics.csv", index=False, encoding="utf-8-sig")
    preds.to_csv(out / "backtest_predictions.csv", index=False, encoding="utf-8-sig")

    nxt = predict_next(df, numeric)
    nxt.to_csv(out / "next_match_prediction.csv", index=False, encoding="utf-8-sig")

    official = res[res["is_friendly"] == 0] if not res.empty else pd.DataFrame()
    context_rows = int(df.loc[pd.to_numeric(df.get("opp_ppg"), errors="coerce").notna(), "official_match_id"].nunique()) if "opp_ppg" in df else 0
    summary = {
        "model_version": "v7-stable-baseline-plus-lineup-visualization",
        "feature_mode": feature_mode,
        "official_known_for_training": official_known,
        "context_retest_threshold": MIN_OFFICIAL_MATCHES_FOR_CONTEXT_RETEST,
        "opponent_context_collected_matches": context_rows,
        "opponent_context_used_in_model": False,
        "evaluated_matches": int(len(res)),
        "evaluated_official_matches": int(len(official)),
        "mean_hits_xi_all": float(res["hits_xi"].mean()) if len(res) else None,
        "mean_hits_xi_official": float(official["hits_xi"].mean()) if len(official) else None,
        "mean_accuracy_xi_official": float(official["accuracy_xi"].mean()) if len(official) else None,
        "mean_brier_model_official": float(official["brier_model"].mean()) if len(official) else None,
        "ensemble_weights": {"model": MODEL_WEIGHT, "continuity": CONTINUITY_WEIGHT},
        "next_match": ({
            "date": str(nxt["date"].iloc[0]),
            "opponent": str(nxt["opponent"].iloc[0]),
            "predicted_xi": nxt.loc[nxt["pred_top11"] == 1, "player_name"].tolist(),
        } if not nxt.empty else None),
        "warning": "Muestra pequeña. El score final es un ranking, no una probabilidad calibrada. El contexto del rival se recopila pero no se activa hasta revalidarlo con más partidos oficiales.",
    }
    (out / "model_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
