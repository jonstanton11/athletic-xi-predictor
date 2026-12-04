"""Small, explicit corrections for exceptional matches that normal scraping cannot infer reliably.

Every entry must include a public source URL. These are historical facts, not model labels
invented from hindsight. They are only used when the normal official-site parser fails.
"""

MATCH_EXCEPTIONS = {
    "1_8579": {
        "status": "abandoned",
        # Rayo Vallecano-Athletic was abandoned with the match clock around 25'.
        # We count 25 minutes of physical load for the starting XI and zero for unused subs.
        "played_minutes": 25,
        "source_url": "https://www.athletic-club.eus/equipos/athletic-club/2026-27/liga/partidos/rayo-vallecano-vs-athletic-club/1_8579/alineaciones/",
        "lineup": [
            (1, "Unai Simón", True),
            (12, "Jesús Areso", True),
            (5, "Yeray Álvarez", True),
            (4, "Aitor Paredes", True),
            (17, "Yuri Berchiche", True),
            (16, "Iñigo Ruiz de Galarreta", True),
            (24, "Beñat Gerenabarrena", True),
            (23, "Robert Navarro", True),
            (28, "Peio Canales", True),
            (7, "Álex Berenguer", True),
            (9, "Iñaki Williams", True),
            (13, "Álex Padilla", False),
            (3, "Dani Vivian", False),
            (6, "Beñat Prados", False),
            (11, "Gorka Guruzeta", False),
            (15, "Hugo Rincón", False),
            (18, "Mikel Jauregizar", False),
            (20, "Alejandro Rego", False),
            (21, "Maroan Sannadi", False),
            (22, "Nico Serrano", False),
            (25, "Álvaro Djaló", False),
            (31, "Johaneko Louis-Jean", False),
            (33, "Imga", False),
        ],
    }
}


def fallback_lineup(match_id: str):
    exc = MATCH_EXCEPTIONS.get(str(match_id))
    if not exc:
        return []
    minutes = int(exc.get("played_minutes", 0))
    rows = []
    for shirt, name, starter in exc.get("lineup", []):
        rows.append({
            "shirt_number": int(shirt),
            "player_name_raw": name,
            "starter": bool(starter),
            "substitute": not bool(starter),
            "minute_marker": None,
            "minutes_played": minutes if starter else 0,
            "played": bool(starter and minutes > 0),
        })
    return rows
