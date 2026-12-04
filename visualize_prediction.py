from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Rectangle
import pandas as pd


def norm_name(value: str) -> str:
    value = "".join(
        c for c in unicodedata.normalize("NFKD", str(value or ""))
        if not unicodedata.combining(c)
    )
    value = value.lower().replace("’", "'")
    value = re.sub(r"[^a-z0-9 ]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


# Preferencias de colocación dentro de un 4-3-3. No afectan a QUIÉN predice el modelo,
# solo a cómo se pinta el XI para que el gráfico se parezca a la posición real del jugador.
# Si aparece un jugador nuevo, el algoritmo usa una asignación automática de su línea.
ROLE_HINTS: dict[str, list[str]] = {
    # Porteros
    "unai simon": ["GK"],
    "alex padilla": ["GK"],
    # Defensas
    "jesus areso": ["RB", "RCB"],
    "andoni gorosabel": ["RB", "LB"],
    "oscar de marcos": ["RB"],
    "inigo lekue": ["RB", "LB"],
    "yuri berchiche": ["LB", "LCB"],
    "adama boiro": ["LB", "LCB"],
    "aymeric laporte": ["LCB", "RCB"],
    "aitor paredes": ["LCB", "RCB"],
    "daniel vivian": ["RCB", "LCB"],
    "dani vivian": ["RCB", "LCB"],
    "yeray alvarez": ["RCB", "LCB"],
    # Centrocampistas
    "inigo ruiz de galarreta": ["RCM", "CM", "LCM"],
    "benat prados": ["CM", "RCM", "LCM"],
    "mikel jauregizar": ["CM", "RCM", "LCM"],
    "benat gerenabarrena": ["CM", "RCM", "LCM"],
    "unai gomez": ["LCM", "RCM", "CM"],
    "oihan sancet": ["RCM", "LCM", "CM"],
    "peio canales": ["LCM", "RCM", "CM"],
    "alejandro rego": ["CM", "LCM", "RCM"],
    # Atacantes
    "inaki williams": ["RW", "ST", "LW"],
    "nico williams": ["LW", "RW"],
    "alex berenguer": ["LW", "RW", "ST"],
    "robert navarro": ["ST", "LW", "RW"],
    "gorka guruzeta": ["ST", "RW", "LW"],
    "maroan sannadi": ["ST", "LW", "RW"],
}

SLOTS_BY_GROUP = {
    "GK": ["GK"],
    "DEF": ["LB", "LCB", "RCB", "RB"],
    "MID": ["LCM", "CM", "RCM"],
    "FWD": ["LW", "ST", "RW"],
}

# Coordenadas en un campo 100 x 100 (Athletic ataca hacia arriba).
SLOT_COORDS = {
    "GK": (50, 8),
    "LB": (15, 31),
    "LCB": (38, 27),
    "RCB": (62, 27),
    "RB": (85, 31),
    "LCM": (27, 55),
    "CM": (50, 50),
    "RCM": (73, 55),
    "LW": (17, 79),
    "ST": (50, 84),
    "RW": (83, 79),
}

SLOT_LABELS = {
    "GK": "POR", "LB": "LI", "LCB": "DFC", "RCB": "DFC", "RB": "LD",
    "LCM": "MC", "CM": "MC", "RCM": "MC", "LW": "EI", "ST": "DC", "RW": "ED",
}


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() and path.stat().st_size > 5 else pd.DataFrame()


def preference_cost(player_name: str, slot: str, slot_index: int) -> float:
    prefs = ROLE_HINTS.get(norm_name(player_name), [])
    if slot in prefs:
        return float(prefs.index(slot))
    # Si no conocemos al jugador, no inventamos un lado: reparto estable de izquierda a derecha.
    return 10.0 + slot_index * 0.01


def assign_line(players: pd.DataFrame, slots: list[str]) -> dict[str, str]:
    """Asigna jugadores a slots minimizando preferencias, sin scipy y con líneas de máx. 4."""
    players = players.reset_index(drop=True)
    n = len(players)
    if n == 0:
        return {}
    slots = slots[:n]

    # Fuerza bruta de permutaciones es trivial: 4! como máximo.
    import itertools

    best_cost = math.inf
    best_perm: tuple[str, ...] | None = None
    player_names = players["player_name"].astype(str).tolist()
    for perm in itertools.permutations(slots, n):
        cost = 0.0
        for i, (name, slot) in enumerate(zip(player_names, perm)):
            cost += preference_cost(name, slot, i)
        if cost < best_cost:
            best_cost = cost
            best_perm = perm

    assert best_perm is not None
    return {name: slot for name, slot in zip(player_names, best_perm)}


def assign_slots(xi: pd.DataFrame) -> dict[str, str]:
    assigned: dict[str, str] = {}
    for group, slots in SLOTS_BY_GROUP.items():
        line = xi[xi["position_group"].astype(str) == group].copy()
        if line.empty:
            continue
        # Mantener primero a los jugadores con mayor score para un fallback determinista.
        line = line.sort_values("final_score", ascending=False)
        assigned.update(assign_line(line, slots))
    return assigned


def squad_numbers(squad_path: Path) -> dict[str, str]:
    squad = read_csv(squad_path)
    if squad.empty:
        return {}
    name_col = "name" if "name" in squad.columns else ("name_raw" if "name_raw" in squad.columns else None)
    if not name_col:
        return {}
    out: dict[str, str] = {}
    for _, r in squad.iterrows():
        num = r.get("shirt_number")
        if pd.isna(num):
            continue
        try:
            num = str(int(float(num)))
        except Exception:
            num = str(num)
        out[norm_name(r[name_col])] = num
    return out


def short_name(name: str, max_len: int = 19) -> str:
    name = str(name).strip()
    replacements = {
        "Iñigo Ruiz de Galarreta": "Ruiz de Galarreta",
        "Beñat Gerenabarrena": "Gerenabarrena",
        "Iñaki Williams": "Iñaki Williams",
        "Nico Williams": "Nico Williams",
    }
    name = replacements.get(name, name)
    if len(name) <= max_len:
        return name
    parts = name.split()
    if len(parts) >= 2:
        candidate = f"{parts[0][0]}. {' '.join(parts[1:])}"
        if len(candidate) <= max_len:
            return candidate
    return name[: max_len - 1] + "…"


def draw_pitch(ax) -> None:
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    ax.axis("off")

    # Campo y líneas.
    ax.add_patch(Rectangle((2, 2), 96, 96, facecolor="#2f7d45", edgecolor="white", linewidth=2.4))
    ax.plot([2, 98], [50, 50], color="white", linewidth=1.8)
    ax.add_patch(Circle((50, 50), 10, fill=False, edgecolor="white", linewidth=1.8))
    ax.add_patch(Circle((50, 50), 0.8, color="white"))

    # Áreas inferiores/superiores.
    ax.add_patch(Rectangle((20, 2), 60, 18, fill=False, edgecolor="white", linewidth=1.8))
    ax.add_patch(Rectangle((36, 2), 28, 7, fill=False, edgecolor="white", linewidth=1.8))
    ax.add_patch(Rectangle((20, 80), 60, 18, fill=False, edgecolor="white", linewidth=1.8))
    ax.add_patch(Rectangle((36, 91), 28, 7, fill=False, edgecolor="white", linewidth=1.8))
    ax.add_patch(Circle((50, 13), 0.7, color="white"))
    ax.add_patch(Circle((50, 87), 0.7, color="white"))
    ax.add_patch(Arc((50, 13), 20, 20, theta1=35, theta2=145, edgecolor="white", linewidth=1.5))
    ax.add_patch(Arc((50, 87), 20, 20, theta1=215, theta2=325, edgecolor="white", linewidth=1.5))


def render(prediction_path: Path, squad_path: Path, output_path: Path) -> Path:
    df = read_csv(prediction_path)
    if df.empty:
        raise SystemExit(f"No hay predicción en {prediction_path}")
    if "pred_top11" not in df.columns:
        raise SystemExit("next_match_prediction.csv no contiene pred_top11")

    xi = df[pd.to_numeric(df["pred_top11"], errors="coerce").fillna(0).astype(int) == 1].copy()
    if len(xi) != 11:
        raise SystemExit(f"La predicción contiene {len(xi)} titulares, no 11.")

    assigned = assign_slots(xi)
    numbers = squad_numbers(squad_path)

    opponent = str(xi["opponent"].iloc[0]) if "opponent" in xi.columns else "Rival"
    date_txt = str(xi["date"].iloc[0]) if "date" in xi.columns else ""
    side = str(xi["athletic_side"].iloc[0]).lower() if "athletic_side" in xi.columns else ""
    if side == "home":
        match_title = f"Athletic Club vs {opponent}"
    elif side == "away":
        match_title = f"{opponent} vs Athletic Club"
    else:
        match_title = f"Athletic Club vs {opponent}"

    fig = plt.figure(figsize=(9.2, 11.2), facecolor="#111111")
    ax = fig.add_axes([0.07, 0.09, 0.86, 0.80])
    draw_pitch(ax)

    for _, row in xi.iterrows():
        name = str(row["player_name"])
        slot = assigned.get(name)
        if not slot:
            continue
        x, y = SLOT_COORDS[slot]
        score = float(pd.to_numeric(row.get("final_score"), errors="coerce")) if pd.notna(row.get("final_score")) else math.nan
        prob = float(pd.to_numeric(row.get("prob_starter_model"), errors="coerce")) if pd.notna(row.get("prob_starter_model")) else math.nan
        shirt = numbers.get(norm_name(name))

        # Marcador de jugador.
        ax.add_patch(Circle((x, y), 3.9, facecolor="#d71920", edgecolor="white", linewidth=2.0, zorder=5))
        if shirt:
            ax.text(x, y, shirt, ha="center", va="center", color="white", fontsize=11, fontweight="bold", zorder=6)
        else:
            ax.text(x, y, SLOT_LABELS.get(slot, ""), ha="center", va="center", color="white", fontsize=9, fontweight="bold", zorder=6)

        name_y = y - 5.6 if y > 15 else y + 5.8
        ax.text(
            x, name_y, short_name(name), ha="center", va="center", color="white",
            fontsize=9.5, fontweight="bold", zorder=7,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#111111", edgecolor="none", alpha=0.84),
        )
        # P = probabilidad del clasificador. Score es el ranking final usado para escoger el XI.
        meta_parts = [SLOT_LABELS.get(slot, slot)]
        if math.isfinite(prob):
            meta_parts.append(f"P {prob*100:.0f}%")
        if math.isfinite(score):
            meta_parts.append(f"S {score:.2f}")
        meta_y = name_y - 3.0 if y > 15 else name_y + 3.0
        ax.text(x, meta_y, " · ".join(meta_parts), ha="center", va="center", color="#eeeeee", fontsize=7.2, zorder=7)

    fig.text(0.5, 0.955, "XI PREDICHO · ATHLETIC CLUB", ha="center", va="center", color="white", fontsize=18, fontweight="bold")
    fig.text(0.5, 0.928, match_title, ha="center", va="center", color="white", fontsize=13)
    fig.text(0.5, 0.906, f"{date_txt} · Formación estimada 4-3-3", ha="center", va="center", color="#dddddd", fontsize=10)
    fig.text(0.5, 0.035, "P = probabilidad del modelo · S = score final de ranking (no calibrado como probabilidad)", ha="center", color="#bbbbbb", fontsize=8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=190, bbox_inches="tight", facecolor=fig.get_facecolor())
    svg_path = output_path.with_suffix(".svg")
    fig.savefig(svg_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    # Salida legible también en consola.
    by_slot = {slot: name for name, slot in assigned.items()}
    print("\n" + "=" * 64)
    print("XI PREDICHO - 4-3-3")
    print(match_title, date_txt)
    print("=" * 64)
    print(f"                    {by_slot.get('ST','')}")
    print(f"{by_slot.get('LW',''):<22}{by_slot.get('RW',''):>22}")
    print()
    print(f"{by_slot.get('LCM',''):<20}{by_slot.get('CM',''):^24}{by_slot.get('RCM',''):>20}")
    print()
    print(f"{by_slot.get('LB',''):<18}{by_slot.get('LCB',''):^18}{by_slot.get('RCB',''):^18}{by_slot.get('RB',''):>18}")
    print()
    print(f"                    {by_slot.get('GK','')}")
    print("=" * 64)
    print(f"Imagen PNG: {output_path}")
    print(f"Imagen SVG: {svg_path}")

    return output_path


def open_file(path: Path) -> None:
    try:
        if os.name == "nt":
            os.startfile(str(path.resolve()))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path.resolve())])
        # En Linux no abrimos por defecto para no romper servidores/headless.
    except Exception as exc:
        print(f"No se pudo abrir automáticamente la imagen: {exc}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pinta el XI predicho sobre un campo de fútbol")
    ap.add_argument("--prediction", default="data/model/next_match_prediction.csv")
    ap.add_argument("--squad", default="data/processed/squad.csv")
    ap.add_argument("--output", default="data/model/xi_predicho.png")
    ap.add_argument("--no-open", action="store_true", help="No abrir la imagen automáticamente en Windows/macOS")
    args = ap.parse_args()

    out = render(Path(args.prediction), Path(args.squad), Path(args.output))
    if not args.no_open:
        open_file(out)


if __name__ == "__main__":
    main()
