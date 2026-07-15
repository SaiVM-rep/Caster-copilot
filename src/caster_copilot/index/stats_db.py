import sqlite3
from datetime import datetime, timezone
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS heroes (
    hero_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hero_patch_stats (
    hero_id INTEGER NOT NULL,
    patch TEXT NOT NULL,
    win_rate REAL NOT NULL,
    pick_rate REAL NOT NULL,
    as_of TEXT NOT NULL,
    PRIMARY KEY (hero_id, patch)
);

CREATE TABLE IF NOT EXISTS teams (
    team_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS matches (
    match_id INTEGER PRIMARY KEY,
    team_id INTEGER NOT NULL,
    team_name TEXT NOT NULL,
    opposing_team_name TEXT,
    is_radiant INTEGER,
    radiant_win INTEGER,
    start_time INTEGER,
    league_name TEXT
);

CREATE TABLE IF NOT EXISTS players (
    account_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS match_gpm (
    match_id INTEGER NOT NULL,
    account_id INTEGER NOT NULL,
    hero_id INTEGER NOT NULL,
    gpm INTEGER NOT NULL,
    start_time INTEGER,
    PRIMARY KEY (match_id, account_id)
);
"""


def get_connection(db_path: Any) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_hero_stats(conn: sqlite3.Connection, hero_stats_raw: list[dict[str, Any]]) -> None:
    as_of = utc_now_iso()
    for hero in hero_stats_raw:
        conn.execute(
            "INSERT OR REPLACE INTO heroes (hero_id, name) VALUES (?, ?)",
            (hero["id"], hero["localized_name"]),
        )
        pro_pick = hero.get("pro_pick") or 0
        pro_win = hero.get("pro_win") or 0
        win_rate = (pro_win / pro_pick) if pro_pick else 0.0
        conn.execute(
            """INSERT OR REPLACE INTO hero_patch_stats
               (hero_id, patch, win_rate, pick_rate, as_of)
               VALUES (?, ?, ?, ?, ?)""",
            (hero["id"], "current", win_rate, pro_pick, as_of),
        )
    conn.commit()


def load_team_matches(
    conn: sqlite3.Connection,
    team_id: int,
    team_name: str,
    matches_raw: list[dict[str, Any]],
) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO teams (team_id, name) VALUES (?, ?)", (team_id, team_name)
    )
    for m in matches_raw:
        conn.execute(
            """INSERT OR REPLACE INTO matches
               (match_id, team_id, team_name, opposing_team_name, is_radiant, radiant_win,
                start_time, league_name)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                m["match_id"], team_id, team_name, m.get("opposing_team_name"),
                int(bool(m.get("radiant"))), int(bool(m.get("radiant_win"))),
                m.get("start_time"), m.get("league_name"),
            ),
        )
    conn.commit()


def load_player(conn: sqlite3.Connection, account_id: int, name: str) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO players (account_id, name) VALUES (?, ?)", (account_id, name)
    )
    conn.commit()


def load_match_gpm(
    conn: sqlite3.Connection,
    match_id: int,
    account_id: int,
    hero_id: int,
    gpm: int,
    start_time: int | None,
) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO match_gpm (match_id, account_id, hero_id, gpm, start_time)
           VALUES (?, ?, ?, ?, ?)""",
        (match_id, account_id, hero_id, gpm, start_time),
    )
    conn.commit()


def hero_win_rate_card(
    conn: sqlite3.Connection, hero_name: str, patch: str = "current"
) -> dict[str, Any] | None:
    row = conn.execute(
        """SELECT h.name, s.win_rate, s.pick_rate, s.as_of
           FROM hero_patch_stats s JOIN heroes h ON h.hero_id = s.hero_id
           WHERE h.name = ? AND s.patch = ?""",
        (hero_name, patch),
    ).fetchone()
    if row is None:
        return None
    return {
        "hero": row["name"],
        "win_rate": row["win_rate"],
        "pick_rate": row["pick_rate"],
        "patch": patch,
        "as_of": row["as_of"],
        "source": "opendota_heroStats",
    }


def team_last_n_results(
    conn: sqlite3.Connection, team_name: str, n: int = 10
) -> dict[str, Any] | None:
    rows = conn.execute(
        """SELECT * FROM matches WHERE team_name = ? ORDER BY start_time DESC LIMIT ?""",
        (team_name, n),
    ).fetchall()
    if not rows:
        return None
    results = [
        {
            "match_id": r["match_id"],
            "opponent": r["opposing_team_name"],
            "won": bool(r["is_radiant"]) == bool(r["radiant_win"]),
        }
        for r in rows
    ]
    return {
        "team": team_name,
        "results": results,
        "source": "opendota_team_matches",
        "as_of": utc_now_iso(),
    }


def player_hero_gpm_card(
    conn: sqlite3.Connection, player_name: str, hero_name: str, n: int = 5
) -> dict[str, Any] | None:
    row = conn.execute(
        """SELECT p.name AS player, h.name AS hero, AVG(g.gpm) AS avg_gpm, COUNT(*) AS n_matches
           FROM match_gpm g
           JOIN players p ON p.account_id = g.account_id
           JOIN heroes h ON h.hero_id = g.hero_id
           WHERE p.name = ? AND h.name = ?
           GROUP BY p.name, h.name""",
        (player_name, hero_name),
    ).fetchone()
    if row is None or row["n_matches"] == 0:
        return None
    return {
        "player": row["player"],
        "hero": row["hero"],
        "avg_gpm": row["avg_gpm"],
        "n_matches": row["n_matches"],
        "source": "opendota_match_details",
        "as_of": utc_now_iso(),
    }


def list_hero_names(conn: sqlite3.Connection) -> list[str]:
    return [r["name"] for r in conn.execute("SELECT name FROM heroes").fetchall()]


def list_team_names(conn: sqlite3.Connection) -> list[str]:
    return [r["name"] for r in conn.execute("SELECT name FROM teams").fetchall()]


def list_player_names(conn: sqlite3.Connection) -> list[str]:
    return [r["name"] for r in conn.execute("SELECT name FROM players").fetchall()]
