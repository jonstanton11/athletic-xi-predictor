from collect_history import extract_callup_players, parse_official_athletic_lineup


def test_callup_parser():
    article = {
        "text": "Cabecera\nConvocatoria Athletic Club:\nUnai Simón, Padilla, Vivian, Paredes, Yeray, Berenguer e Imga.\nPie"
    }
    players = extract_callup_players(article)
    assert players == ["Unai Simón", "Padilla", "Vivian", "Paredes", "Yeray", "Berenguer", "Imga"]


def test_lineup_parser():
    html = """
    <html><body>
    <h3>Athletic Club</h3><h2>Titulares</h2>
    <span>1</span><span>Unai Simón</span>
    <span>12</span><span>Areso</span><span>58’</span>
    <h2>Suplentes</h2>
    <span>10</span><span>Nico Williams</span><span>58’</span>
    <span>13</span><span>Padilla</span>
    <h2>Entrenador</h2><h4>Edin Terzić</h4>
    </body></html>
    """
    rows = parse_official_athletic_lineup(html)
    assert len(rows) == 4
    d = {r["player_name_raw"]: r for r in rows}
    assert d["Unai Simón"]["starter"] is True and d["Unai Simón"]["minutes_played"] == 90
    assert d["Areso"]["minutes_played"] == 58
    assert d["Nico Williams"]["minutes_played"] == 32
    assert d["Padilla"]["minutes_played"] == 0


def test_split_minute_tokens():
    from collect_history import _parse_player_section
    starters = _parse_player_section(["4", "Paredes", "58", "’", "5", "Yeray"], True)
    assert len(starters) == 2
    assert starters[0]["player_name_raw"] == "Paredes"
    assert starters[0]["minutes_played"] == 58
    assert starters[1]["minutes_played"] == 90
    subs = _parse_player_section(["18", "Jauregizar", "58", "’", "20", "Rego"], False)
    assert subs[0]["minutes_played"] == 32
    assert subs[1]["minutes_played"] == 0


def test_squad_separate_shirt_number():
    from collect_history import parse_squad
    html = "<div>Defensas</div><div>12</div><div>Areso</div><div>14</div><div>Laporte</div><div>Equipo técnico</div>"
    rows = parse_squad(html)
    assert [r["name_raw"] for r in rows] == ["Areso", "Laporte"]
    assert [r["shirt_number"] for r in rows] == [12, 14]


def test_schedule_context_postponed():
    from collect_history import build_schedule_context_map
    html = '''<div><span>Rayo Vallecano - Athletic Club2026-10-10</span><span>Jornada 8</span><span>Aplazado</span><span>sábado 10/10 14:00h</span><a href="/equipos/athletic-club/2026-27/liga/partidos/rayo-vallecano-vs-athletic-club/1_8579/">Ver previa</a></div>'''
    ctx = build_schedule_context_map(html, "2026-27")["1_8579"]
    assert ctx["date"] == "2026-10-10"
    assert ctx["status"] == "postponed"


if __name__ == "__main__":
    test_callup_parser()
    test_lineup_parser()
    test_split_minute_tokens()
    test_squad_separate_shirt_number()
    test_schedule_context_postponed()
    print("OK: 5 tests")
