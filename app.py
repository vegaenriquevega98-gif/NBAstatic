import streamlit as st
import requests
import pandas as pd
import numpy as np
import unicodedata
import json
import time
from difflib import get_close_matches
import plotly.graph_objects as go
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import norm, poisson
from datetime import datetime
from zoneinfo import ZoneInfo

# ---------------------------------------------------------
# CONFIGURACIÓN DE PÁGINA Y ESTILOS UI MODERNOS
# ---------------------------------------------------------
st.set_page_config(
    page_title="NBA Quant Analytics Pro",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at 12% 0%, #131C31 0%, #090D16 48%, #060911 100%);
        color: #F3F4F6;
    }

    .block-container {
        padding-top: 1.3rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }

    section[data-testid="stSidebar"] {
        background-color: #0B101B;
        border-right: 1px solid rgba(255, 255, 255, 0.06);
    }

    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(22, 30, 48, 0.85), rgba(13, 18, 30, 0.92));
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
        transition: transform 0.18s ease, border-color 0.18s ease;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        border-color: rgba(59, 130, 246, 0.45);
    }
    div[data-testid="stMetricLabel"] p {
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #9CA3AF !important;
    }
    div[data-testid="stMetricValue"] div {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.38rem !important;
        font-weight: 700 !important;
        color: #F9FAFB !important;
    }

    div[data-baseweb="tab-list"] {
        background-color: rgba(17, 24, 39, 0.85);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.07);
        gap: 6px;
        overflow-x: auto;
    }
    button[data-baseweb="tab"] {
        border-radius: 8px !important;
        padding: 8px 14px !important;
        font-weight: 600 !important;
        font-size: 0.84rem !important;
        color: #9CA3AF !important;
        border: none !important;
        background: transparent !important;
        transition: all 0.15s ease;
    }
    button[data-baseweb="tab"]:hover {
        color: #F3F4F6 !important;
        background: rgba(255, 255, 255, 0.05) !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
        color: #FFFFFF !important;
        box-shadow: 0 2px 10px rgba(37, 99, 235, 0.35);
    }
    div[data-baseweb="tab-highlight"] {
        display: none !important;
    }

    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        border: 1px solid rgba(255, 255, 255, 0.12);
        background: rgba(30, 41, 59, 0.8);
        color: #F3F4F6;
        transition: all 0.18s ease;
    }
    .stButton > button:hover {
        border-color: #3B82F6;
        background: rgba(37, 99, 235, 0.25);
        color: #FFFFFF;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #10B981 0%, #059669 100%);
        border: none;
        color: #FFFFFF;
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.3);
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        overflow: hidden;
    }

    .player-hero-card {
        background: linear-gradient(135deg, rgba(23, 32, 53, 0.92) 0%, rgba(13, 19, 33, 0.96) 100%);
        border: 1px solid rgba(59, 130, 246, 0.22);
        border-radius: 16px;
        padding: 18px 22px;
        margin-bottom: 1.2rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-pill {
        display: inline-block;
        background: rgba(59, 130, 246, 0.15);
        color: #60A5FA;
        border: 1px solid rgba(59, 130, 246, 0.35);
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-healthy {
        background-color: rgba(16, 185, 129, 0.16);
        color: #34D399;
        border: 1px solid rgba(52, 211, 153, 0.4);
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .badge-gtd {
        background-color: rgba(245, 158, 11, 0.16);
        color: #FBBF24;
        border: 1px solid rgba(251, 191, 36, 0.45);
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .badge-out {
        background-color: rgba(239, 68, 68, 0.18);
        color: #F87171;
        border: 1px solid rgba(248, 113, 113, 0.45);
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# CONSTANTES GLOBALES
# ---------------------------------------------------------
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}

NBA_TZ = ZoneInfo("America/New_York")

SEASON_OPTIONS = {
    "2026-27 (Actual)": 2027,
    "2025-26": 2026,
    "2024-25": 2025,
}

DISCRETE_METRICS = {"3PM", "STL", "BLK", "STOCKS", "TOV"}
SCORING_PACE_METRICS = {"PTS", "PRA", "PR", "PA", "3PM"}

METRIC_SPANISH_NAMES = {
    "PTS": "Puntos",
    "REB": "Rebotes",
    "AST": "Asistencias",
    "3PM": "Triples",
    "PRA": "Pts+Reb+Ast (PRA)",
    "PR": "Pts+Reb (PR)",
    "PA": "Pts+Ast (PA)",
    "RA": "Reb+Ast (RA)",
    "STOCKS": "Robos+Tapones",
}

ODDS_MARKET_MAP = {
    "player_points": ("PTS", "Puntos (PTS)"),
    "player_rebounds": ("REB", "Rebotes (REB)"),
    "player_assists": ("AST", "Asistencias (AST)"),
    "player_threes": ("3PM", "Triples (3PM)"),
    "player_points_rebounds_assists": ("PRA", "Pts+Reb+Ast (PRA)"),
    "player_points_rebounds": ("PR", "Pts+Reb (PR)"),
    "player_points_assists": ("PA", "Pts+Ast (PA)"),
    "player_rebounds_assists": ("RA", "Reb+Ast (RA)"),
    "player_blocks_steals": ("STOCKS", "Robos+Tapones (STOCKS)"),
}

LIVE_QUEUE_FILE = "live_chat_queue.json"

ALIAS_COMUNES = {
    "lebron": "lebron james",
    "curry": "stephen curry",
    "curri": "stephen curry",
    "steph": "stephen curry",
    "luka": "luka doncic",
    "doncic": "luka doncic",
    "doncik": "luka doncic",
    "giannis": "giannis antetokounmpo",
    "antetokounmpo": "giannis antetokounmpo",
    "antetokumpo": "giannis antetokounmpo",
    "jokic": "nikola jokic",
    "yokic": "nikola jokic",
    "shai": "shai gilgeous alexander",
    "sga": "shai gilgeous alexander",
    "tatum": "jayson tatum",
    "kd": "kevin durant",
    "durant": "kevin durant",
    "ad": "anthony davis",
    "wemby": "victor wembanyama",
    "wembanyama": "victor wembanyama",
    "ant": "anthony edwards",
    "brunson": "jalen brunson",
    "haliburton": "tyrese haliburton",
    "mitchell": "donovan mitchell",
    "booker": "devin booker",
    "morant": "ja morant",
    "ja": "ja morant",
    "kyrie": "kyrie irving",
    "embiid": "joel embiid",
    "maxey": "tyrese maxey",
    "trae": "trae young",
    "lamelo": "lamelo ball",
    "sengun": "alperen sengun",
    "sabonis": "domantas sabonis",
    "fox": "deaaron fox",
    "banchero": "paolo banchero",
    "kat": "karl anthony towns",
    "butler": "jimmy butler",
    "bam": "bam adebayo",
    "harden": "james harden",
    "kawhi": "kawhi leonard",
}


# ---------------------------------------------------------
# UTILIDADES DE NORMALIZACIÓN Y CÁLCULO DE VALOR (EV+ / NO-VIG)
# ---------------------------------------------------------
def _normalize_text(text: str) -> str:
    """Elimina tildes, puntos y sufijos (Jr., III) para empatar nombres entre APIs."""
    if not text:
        return ""
    nfkd = unicodedata.normalize("NFKD", str(text))
    ascii_str = "".join(c for c in nfkd if not unicodedata.combining(c)).lower()
    for ch in [".", ",", "'", "-"]:
        ascii_str = ascii_str.replace(ch, " ")
    tokens = [t for t in ascii_str.split() if t not in {"jr", "sr", "ii", "iii", "iv"}]
    return " ".join(tokens)


def compute_no_vig_pair(odds_over: float, odds_under: float) -> dict:
    """Elimina el margen (vig) de un mercado bilateral Over/Under."""
    if odds_over <= 1.0 or odds_under <= 1.0:
        return {
            "vig_pct": 0.0,
            "novig_prob_over": 50.0,
            "novig_prob_under": 50.0,
            "novig_odds_over": 2.0,
            "novig_odds_under": 2.0,
        }
    imp_over = 1.0 / odds_over
    imp_under = 1.0 / odds_under
    total_imp = imp_over + imp_under
    vig_pct = (total_imp - 1.0) * 100.0
    p_over = (imp_over / total_imp) * 100.0
    p_under = (imp_under / total_imp) * 100.0
    return {
        "vig_pct": round(vig_pct, 2),
        "novig_prob_over": round(p_over, 1),
        "novig_prob_under": round(p_under, 1),
        "novig_odds_over": round(100.0 / p_over, 2) if p_over > 0.5 else 99.0,
        "novig_odds_under": round(100.0 / p_under, 2) if p_under > 0.5 else 99.0,
    }


def evaluate_bet_value(model_prob_pct: float, decimal_odds: float) -> dict:
    if decimal_odds <= 1.0 or model_prob_pct <= 0.0:
        return {
            "implied_prob": 0.0,
            "edge_pct": 0.0,
            "ev_pct": -100.0,
            "ev_quality_score": -100.0,
            "kelly_quarter_pct": 0.0,
            "is_value": False,
            "is_realistic_value": False,
        }

    p = model_prob_pct / 100.0
    q = 1.0 - p
    b = decimal_odds - 1.0

    implied_prob = (1.0 / decimal_odds) * 100.0
    edge_pct = model_prob_pct - implied_prob
    ev_pct = ((p * decimal_odds) - 1.0) * 100.0
    ev_quality_score = ev_pct * (p ** 0.5) if ev_pct > 0.0 else ev_pct

    is_value = ev_pct > 0.0
    is_realistic_value = is_value and (model_prob_pct >= 45.0)

    kelly_full = max(0.0, ((b * p) - q) / b)
    kelly_fraction = 0.25 if is_realistic_value else 0.125
    kelly_quarter_pct = round(kelly_full * kelly_fraction * 100.0, 2)

    return {
        "implied_prob": round(implied_prob, 1),
        "edge_pct": round(edge_pct, 1),
        "ev_pct": round(ev_pct, 1),
        "ev_quality_score": round(ev_quality_score, 2),
        "kelly_quarter_pct": kelly_quarter_pct,
        "is_value": is_value,
        "is_realistic_value": is_realistic_value,
    }


def _parse_made_attempted(val: str) -> tuple[float, float]:
    try:
        made, att = str(val).split("-")
        return float(made), float(att)
    except (ValueError, AttributeError):
        return 0.0, 0.0


def _safe_float(val) -> float:
    try:
        return float(val)
    except (ValueError, TypeError):
        return 0.0


def ensure_derived_gamelog_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame() if df is None else df

    out = df.copy()

    for base_col in ["MIN", "PTS", "REB", "AST", "3PM", "3PA", "FGA", "FTA", "STL", "BLK", "TOV"]:
        if base_col not in out.columns:
            out[base_col] = 0.0
        else:
            out[base_col] = pd.to_numeric(out[base_col], errors="coerce").fillna(0.0)

    if "Oponente" not in out.columns:
        if "Rival" in out.columns:
            out["Oponente"] = (
                out["Rival"]
                .astype(str)
                .str.replace(r"^(vs|@)\s*", "", regex=True)
                .str.strip()
            )
        else:
            out["Oponente"] = "N/A"

    if "PRA" not in out.columns:
        out["PRA"] = out["PTS"] + out["REB"] + out["AST"]
    if "PR" not in out.columns:
        out["PR"] = out["PTS"] + out["REB"]
    if "PA" not in out.columns:
        out["PA"] = out["PTS"] + out["AST"]
    if "RA" not in out.columns:
        out["RA"] = out["REB"] + out["AST"]
    if "STOCKS" not in out.columns:
        out["STOCKS"] = out["STL"] + out["BLK"]

    if "DD" not in out.columns or "TD" not in out.columns:
        dd_counts = (
            (out["PTS"] >= 10).astype(int)
            + (out["REB"] >= 10).astype(int)
            + (out["AST"] >= 10).astype(int)
            + (out["STL"] >= 10).astype(int)
            + (out["BLK"] >= 10).astype(int)
        )
        out["DD"] = (dd_counts >= 2).astype(int)
        out["TD"] = (dd_counts >= 3).astype(int)

    if "Uso_36m" not in out.columns:
        poss_used = out["FGA"] + 0.44 * out["FTA"] + out["TOV"]
        out["Uso_36m"] = np.where(
            out["MIN"] > 0,
            np.round((poss_used / out["MIN"].replace(0, np.nan)) * 36.0, 1),
            0.0,
        )
        out["Uso_36m"] = pd.Series(out["Uso_36m"]).fillna(0.0).values

    if "Descanso" not in out.columns:
        if "Fecha" in out.columns:
            dates_dt = pd.to_datetime(out["Fecha"], errors="coerce")
            rest_labels = []
            for i in range(len(out)):
                if i + 1 < len(out) and pd.notna(dates_dt.iloc[i]) and pd.notna(dates_dt.iloc[i + 1]):
                    days_diff = int((dates_dt.iloc[i] - dates_dt.iloc[i + 1]).days) - 1
                    if days_diff <= 0:
                        rest_labels.append("0d (Back-to-Back)")
                    elif days_diff == 1:
                        rest_labels.append("1d (Normal)")
                    else:
                        rest_labels.append("2+d (Descansado)")
                else:
                    rest_labels.append("2+d (Descansado)")
            out["Descanso"] = rest_labels
        else:
            out["Descanso"] = "1d (Normal)"

    return out


# ---------------------------------------------------------
# COLA DE TIKTOK LIVE (SOPORTE LOCAL JSON + GOOGLE SHEETS OPCIONAL)
# ---------------------------------------------------------
def load_tiktok_live_queue() -> list[dict]:
    items: list[dict] = []

    try:
        if hasattr(st, "secrets") and "gcp_service_account" in st.secrets and "TIKTOK_SHEET_ID" in st.secrets:
            import gspread
            gc = gspread.service_account_from_dict(dict(st.secrets["gcp_service_account"]))
            sh = gc.open_by_key(st.secrets["TIKTOK_SHEET_ID"])
            ws = sh.sheet1
            records = ws.get_all_records()
            for r in reversed(records[-25:]):
                if r.get("player_query"):
                    items.append({
                        "id": str(r.get("id", "")),
                        "user": str(r.get("user", "espectador")),
                        "raw_comment": str(r.get("raw_comment", "")),
                        "player_query": str(r.get("player_query", "")),
                        "line": _safe_float(r["line"]) if r.get("line") not in ("", None) else None,
                        "market": str(r.get("market", "PRA")).upper(),
                        "timestamp": str(r.get("timestamp", "")),
                    })
            if items:
                return items
    except Exception:
        pass

    try:
        with open(LIVE_QUEUE_FILE, "r", encoding="utf-8") as f:
            local_data = json.load(f)
            if isinstance(local_data, list) and local_data:
                return local_data
    except (FileNotFoundError, json.JSONDecodeError):
        pass

    return st.session_state.get("tiktok_live_queue", [])


def push_tiktok_live_item(item: dict) -> None:
    current = st.session_state.get("tiktok_live_queue", [])
    current.insert(0, item)
    current = current[:25]
    st.session_state["tiktok_live_queue"] = current
    try:
        with open(LIVE_QUEUE_FILE, "w", encoding="utf-8") as f:
            json.dump(current, f, ensure_ascii=False, indent=2)
    except OSError:
        pass


# ---------------------------------------------------------
# EXTRACCIÓN DE DATOS ESPN (EQUIPOS, LESIONES, DEFENSA/PACE, CALENDARIO)
# ---------------------------------------------------------
@st.cache_data(ttl=3600)
def fetch_nba_teams() -> list[dict]:
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams?limit=50"
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    teams = []
    for entry in data.get("sports", [{}])[0].get("leagues", [{}])[0].get("teams", []):
        team = entry.get("team", {})
        logos = team.get("logos", [])
        teams.append(
            {
                "id": str(team.get("id")),
                "name": team.get("displayName", "N/A"),
                "nickname": team.get("name", ""),
                "abbr": team.get("abbreviation", ""),
                "logo": logos[0].get("href", "") if logos else "",
            }
        )
    return sorted(teams, key=lambda x: x["name"])


@st.cache_data(ttl=600)
def fetch_nba_injuries() -> dict:
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries"
    by_id: dict[str, dict] = {}
    by_name: dict[str, dict] = {}
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException:
        return {"by_id": by_id, "by_name": by_name}

    for team_entry in data.get("injuries", []):
        team_abbr = team_entry.get("team", {}).get("abbreviation", "")
        for inj in team_entry.get("injuries", []):
            ath = inj.get("athlete", {})
            aid = str(ath.get("id", ""))
            full_name = ath.get("fullName") or ath.get("displayName", "")
            status = inj.get("status", "Questionable")
            details = inj.get("details", {})
            detail_txt = details.get("detail") or inj.get("shortComment") or inj.get("longComment", "")
            ret_date = details.get("returnDate", "")

            st_lower = str(status).lower()
            if "out" in st_lower or "injur" in st_lower or "susp" in st_lower:
                tag = f"🚑 {status}"
                severity = "out"
            else:
                tag = f"⚠️ {status}"
                severity = "gtd"

            record = {
                "status": status,
                "tag": tag,
                "severity": severity,
                "detail": detail_txt,
                "return_date": ret_date,
                "team_abbr": team_abbr,
            }
            if aid:
                by_id[aid] = record
            norm_n = _normalize_text(full_name)
            if norm_n:
                by_name[norm_n] = record

    return {"by_id": by_id, "by_name": by_name}


def lookup_player_injury(injuries_index: dict, athlete_id: str, player_name: str) -> dict | None:
    if not injuries_index:
        return None
    if athlete_id in injuries_index.get("by_id", {}):
        return injuries_index["by_id"][athlete_id]
    norm_n = _normalize_text(player_name)
    return injuries_index.get("by_name", {}).get(norm_n)


@st.cache_data(ttl=1800)
def fetch_team_defensive_profiles() -> dict[str, dict]:
    url = "https://site.api.espn.com/apis/v2/sports/basketball/nba/standings"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException:
        return {}

    raw_teams = []
    for conf in data.get("children", []):
        entries = conf.get("standings", {}).get("entries", [])
        for entry in entries:
            team = entry.get("team", {})
            tid = str(team.get("id", ""))
            abbr = team.get("abbreviation", "")
            name = team.get("displayName", abbr)
            stats_list = entry.get("stats", [])
            smap = {s.get("name"): _safe_float(s.get("value", 0)) for s in stats_list}

            gp = smap.get("gamesPlayed", 0.0)
            if gp <= 0:
                gp = smap.get("wins", 0.0) + smap.get("losses", 0.0)

            ppg_for = smap.get("avgPointsFor", 0.0)
            ppg_against = smap.get("avgPointsAgainst", 0.0)

            if ppg_for <= 0 and gp > 0 and smap.get("pointsFor", 0.0) > 0:
                ppg_for = smap["pointsFor"] / gp
            if ppg_against <= 0 and gp > 0 and smap.get("pointsAgainst", 0.0) > 0:
                ppg_against = smap["pointsAgainst"] / gp

            if ppg_for <= 0:
                ppg_for = 114.0
            if ppg_against <= 0:
                ppg_against = 114.0

            raw_teams.append(
                {
                    "id": tid,
                    "abbr": abbr,
                    "name": name,
                    "wins": int(smap.get("wins", 0)),
                    "losses": int(smap.get("losses", 0)),
                    "ppg_for": round(ppg_for, 1),
                    "ppg_against": round(ppg_against, 1),
                    "pace_index": round(ppg_for + ppg_against, 1),
                }
            )

    if not raw_teams:
        return {}

    sorted_def = sorted(raw_teams, key=lambda x: x["ppg_against"])
    for idx, t in enumerate(sorted_def, start=1):
        t["def_rank"] = idx

    sorted_pace = sorted(raw_teams, key=lambda x: x["pace_index"], reverse=True)
    for idx, t in enumerate(sorted_pace, start=1):
        t["pace_rank"] = idx

    league_avg_allowed = float(np.mean([t["ppg_against"] for t in raw_teams]))
    profiles: dict[str, dict] = {}
    for t in raw_teams:
        adj_factor = float(np.clip(t["ppg_against"] / max(league_avg_allowed, 90.0), 0.90, 1.12))
        t["adj_factor"] = round(adj_factor, 4)
        profiles[t["id"]] = t
        if t["abbr"]:
            profiles[t["abbr"]] = t

    return profiles


@st.cache_data(ttl=180)
def fetch_scoreboard_by_date(date_yyyymmdd: str) -> list[dict]:
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
    try:
        resp = requests.get(
            url,
            params={"dates": date_yyyymmdd, "limit": 50},
            headers=HEADERS,
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException:
        return []

    games = []
    for event in data.get("events", []):
        event_id = str(event.get("id", ""))
        comps = event.get("competitions", [])
        if not comps:
            continue
        comp = comps[0]
        competitors = comp.get("competitors", [])
        if len(competitors) < 2:
            continue

        home = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
        away = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])

        home_team = home.get("team", {})
        away_team = away.get("team", {})

        home_abbr = home_team.get("abbreviation") or home_team.get("shortDisplayName", "LOC")
        away_abbr = away_team.get("abbreviation") or away_team.get("shortDisplayName", "VIS")

        status_type = event.get("status", {}).get("type", {})
        state = status_type.get("state", "pre")
        short_detail = status_type.get("shortDetail", "Programado")

        away_score = away.get("score", "")
        home_score = home.get("score", "")
        if state in {"in", "post"} and away_score != "" and home_score != "":
            score_tag = f"{away_abbr} {away_score} @ {home_abbr} {home_score}"
        else:
            score_tag = f"{away_abbr} @ {home_abbr}"

        odds_list = comp.get("odds", [])
        over_under = None
        spread_val = None
        odds_details = ""
        if odds_list:
            primary_odds = odds_list[0]
            if primary_odds.get("overUnder") is not None:
                over_under = _safe_float(primary_odds.get("overUnder"))
            if primary_odds.get("spread") is not None:
                spread_val = _safe_float(primary_odds.get("spread"))
            odds_details = primary_odds.get("details", "")

        games.append(
            {
                "event_id": event_id,
                "date_yyyymmdd": date_yyyymmdd,
                "date_str": f"{date_yyyymmdd[:4]}-{date_yyyymmdd[4:6]}-{date_yyyymmdd[6:8]}",
                "state": state,
                "status_detail": short_detail,
                "matchup": f"{away_abbr} @ {home_abbr}",
                "label": f"{score_tag}  •  {short_detail}",
                "home_id": str(home_team.get("id", "")),
                "home_name": home_team.get("displayName", home_abbr),
                "home_abbr": home_abbr,
                "home_logo": home_team.get("logo", ""),
                "away_id": str(away_team.get("id", "")),
                "away_name": away_team.get("displayName", away_abbr),
                "away_abbr": away_abbr,
                "away_logo": away_team.get("logo", ""),
                "over_under": over_under,
                "spread": spread_val,
                "odds_details": odds_details,
            }
        )
    return games


@st.cache_data(ttl=600)
def fetch_team_next_game(team_id: str, season: int) -> dict | None:
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{team_id}/schedule"
    try:
        resp = requests.get(url, params={"season": season}, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException:
        return None

    upcoming_candidates = []
    for event in data.get("events", []):
        comps = event.get("competitions", [])
        if not comps:
            continue
        comp = comps[0]
        state = comp.get("status", {}).get("type", {}).get("state", "pre")
        if state not in {"pre", "in"}:
            continue

        raw_date = event.get("date", "")
        try:
            dt_utc = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
            dt_et = dt_utc.astimezone(NBA_TZ)
            date_yyyymmdd = dt_et.strftime("%Y%m%d")
            date_str = dt_et.strftime("%Y-%m-%d")
        except ValueError:
            continue

        competitors = comp.get("competitors", [])
        if len(competitors) < 2:
            continue

        home = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
        away = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])

        home_t = home.get("team", {})
        away_t = away.get("team", {})
        home_abbr = home_t.get("abbreviation", "LOC")
        away_abbr = away_t.get("abbreviation", "VIS")
        short_detail = comp.get("status", {}).get("type", {}).get("shortDetail", "Programado")

        upcoming_candidates.append(
            {
                "sort_ts": dt_utc.timestamp(),
                "event_id": str(event.get("id", "")),
                "date_yyyymmdd": date_yyyymmdd,
                "date_str": date_str,
                "state": state,
                "status_detail": short_detail,
                "matchup": f"{away_abbr} @ {home_abbr}",
                "label": f"{away_abbr} @ {home_abbr}  •  {short_detail}",
                "home_id": str(home_t.get("id", "")),
                "home_name": home_t.get("displayName", home_abbr),
                "home_abbr": home_abbr,
                "home_logo": home_t.get("logos", [{}])[0].get("href", "") if home_t.get("logos") else "",
                "away_id": str(away_t.get("id", "")),
                "away_name": away_t.get("displayName", away_abbr),
                "away_abbr": away_abbr,
                "away_logo": away_t.get("logos", [{}])[0].get("href", "") if away_t.get("logos") else "",
                "over_under": None,
                "spread": None,
                "odds_details": "",
            }
        )

    if not upcoming_candidates:
        return None

    upcoming_candidates.sort(key=lambda x: x["sort_ts"])
    next_g = upcoming_candidates[0]

    sb_games = fetch_scoreboard_by_date(next_g["date_yyyymmdd"])
    for sbg in sb_games:
        if sbg["event_id"] == next_g["event_id"] or (
            sbg["home_id"] == next_g["home_id"] and sbg["away_id"] == next_g["away_id"]
        ):
            next_g["over_under"] = sbg.get("over_under")
            next_g["spread"] = sbg.get("spread")
            next_g["odds_details"] = sbg.get("odds_details", "")
            break

    return next_g


def _fetch_roster_raw(team_id: str) -> list[dict]:
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{team_id}/roster"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException:
        return []

    raw_athletes = data.get("athletes", [])
    players = []

    for item in raw_athletes:
        group = item.get("items", [item]) if "items" in item else [item]
        for p in group:
            if not p.get("id"):
                continue
            headshot = p.get("headshot", {}).get("href", "")
            pos = p.get("position", {}).get("abbreviation", "-")
            players.append(
                {
                    "id": str(p["id"]),
                    "name": p.get("fullName") or p.get("displayName", "Jugador"),
                    "jersey": p.get("jersey", "-"),
                    "position": pos,
                    "age": p.get("age", "-"),
                    "height": p.get("displayHeight", "-"),
                    "weight": p.get("displayWeight", "-"),
                    "headshot": headshot,
                }
            )
    return sorted(players, key=lambda x: x["name"])


@st.cache_data(ttl=3600)
def fetch_team_roster(team_id: str) -> list[dict]:
    return _fetch_roster_raw(team_id)


@st.cache_data(ttl=3600)
def build_global_player_directory() -> list[dict]:
    teams = fetch_nba_teams()
    directory = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        rosters = list(ex.map(lambda t: _fetch_roster_raw(t["id"]), teams))
        for team_obj, plist in zip(teams, rosters):
            for p in plist:
                directory.append({
                    **p,
                    "team_id": team_obj["id"],
                    "team_abbr": team_obj["abbr"],
                    "team_name": team_obj["name"],
                    "team_logo": team_obj["logo"],
                    "norm_name": _normalize_text(p["name"]),
                })
    return directory


def resolve_player_from_query(query: str, directory: list[dict]) -> dict | None:
    """
    Encuentra un jugador NBA por nombre completo, apellido, alias o coincidencia difusa
    (tolera errores de escritura en el chat como 'curri', 'doncik', 'antetokumpo').
    """
    q_norm = _normalize_text(query)
    if not q_norm or not directory:
        return None

    # 1. Revisar alias comunes si el usuario escribió apodo o falta común
    if q_norm in ALIAS_COMUNES:
        target_alias = ALIAS_COMUNES[q_norm]
        for p in directory:
            if p["norm_name"] == target_alias:
                return p

    # 2. Coincidencia exacta
    for p in directory:
        if p["norm_name"] == q_norm:
            return p

    # 3. Coincidencia parcial / subcadena
    matches = [p for p in directory if q_norm in p["norm_name"]]
    if matches:
        return matches[0]

    # 4. Coincidencia difusa sobre nombre completo
    all_norms = [p["norm_name"] for p in directory]
    close_full = get_close_matches(q_norm, all_norms, n=1, cutoff=0.60)
    if close_full:
        for p in directory:
            if p["norm_name"] == close_full[0]:
                return p

    # 5. Coincidencia difusa palabra por palabra (ej. 'curri' contra ['stephen', 'curry'])
    best_p = None
    best_score = 0.0
    for p in directory:
        tokens = p["norm_name"].split()
        close_tok = get_close_matches(q_norm, tokens, n=1, cutoff=0.70)
        if close_tok:
            score = len(close_tok[0]) / max(len(q_norm), len(close_tok[0]))
            if score > best_score:
                best_score = score
                best_p = p
    return best_p


def _fetch_gamelog_raw(athlete_id: str, season: int) -> pd.DataFrame:
    url = f"https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{athlete_id}/gamelog"
    try:
        resp = requests.get(url, params={"season": season}, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException:
        return pd.DataFrame()

    labels = data.get("labels", [])
    events_meta = data.get("events", {})
    season_types = data.get("seasonTypes", [])

    rows = []
    for stype in season_types:
        phase_name = stype.get("displayName", "Regular Season")
        if "preseason" in phase_name.lower():
            continue

        for cat in stype.get("categories", []):
            for ev in cat.get("events", []):
                eid = str(ev.get("eventId", ""))
                stats_arr = ev.get("stats", [])
                if not labels or len(stats_arr) != len(labels):
                    continue

                stat_map = dict(zip(labels, stats_arr))
                meta = events_meta.get(eid, {})

                raw_date = meta.get("gameDate", "")
                try:
                    dt = datetime.fromisoformat(raw_date.replace("Z", "+00:00"))
                    date_str = dt.strftime("%Y-%m-%d")
                except ValueError:
                    date_str = raw_date[:10]

                opp = meta.get("opponent", {}).get("abbreviation", "N/A")
                at_vs = meta.get("atVs", "vs")
                result = meta.get("gameResult", "-")

                fgm, fga = _parse_made_attempted(stat_map.get("FG", "0-0"))
                tpm, tpa = _parse_made_attempted(stat_map.get("3PT", "0-0"))
                ftm, fta = _parse_made_attempted(stat_map.get("FT", "0-0"))

                pts = _safe_float(stat_map.get("PTS", 0))
                reb = _safe_float(stat_map.get("REB", 0))
                ast = _safe_float(stat_map.get("AST", 0))
                stl = _safe_float(stat_map.get("STL", 0))
                blk = _safe_float(stat_map.get("BLK", 0))
                tov = _safe_float(stat_map.get("TO", 0))
                mins = _safe_float(stat_map.get("MIN", 0))

                double_digit_cats = sum(1 for v in (pts, reb, ast, stl, blk) if v >= 10)
                poss_used = fga + 0.44 * fta + tov
                usage_idx = round((poss_used / mins) * 36.0, 1) if mins > 0 else 0.0

                rows.append(
                    {
                        "Fecha": date_str,
                        "Fase": phase_name,
                        "Oponente": opp,
                        "Rival": f"{at_vs} {opp}",
                        "Localía": "Local" if at_vs == "vs" else "Visitante",
                        "Resultado": result,
                        "MIN": mins,
                        "PTS": pts,
                        "REB": reb,
                        "AST": ast,
                        "3PM": tpm,
                        "3PA": tpa,
                        "FGM": fgm,
                        "FGA": fga,
                        "FG%": _safe_float(stat_map.get("FG%", 0)),
                        "3P%": _safe_float(stat_map.get("3P%", 0)),
                        "FTM": ftm,
                        "FTA": fta,
                        "FT%": _safe_float(stat_map.get("FT%", 0)),
                        "STL": stl,
                        "BLK": blk,
                        "TOV": tov,
                        "PRA": pts + reb + ast,
                        "PR": pts + reb,
                        "PA": pts + ast,
                        "RA": reb + ast,
                        "STOCKS": stl + blk,
                        "Uso_36m": usage_idx,
                        "DD": 1 if double_digit_cats >= 2 else 0,
                        "TD": 1 if double_digit_cats >= 3 else 0,
                    }
                )

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["Fecha", "Rival"]).sort_values("Fecha", ascending=False).reset_index(drop=True)
    return ensure_derived_gamelog_columns(df)


@st.cache_data(ttl=900)
def fetch_player_gamelog(athlete_id: str, season: int, _schema_v: int = 4) -> pd.DataFrame:
    return ensure_derived_gamelog_columns(_fetch_gamelog_raw(athlete_id, season))


def _fetch_live_boxscore_raw(event_id: str) -> dict[str, dict]:
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary"
    try:
        resp = requests.get(url, params={"event": event_id}, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except requests.RequestException:
        return {}

    live_map: dict[str, dict] = {}
    players_blocks = data.get("boxscore", {}).get("players", [])
    for team_block in players_blocks:
        stat_groups = team_block.get("statistics", [])
        if not stat_groups:
            continue
        labels = stat_groups[0].get("labels", [])
        athletes = stat_groups[0].get("athletes", [])
        if not labels:
            continue

        for ath_entry in athletes:
            ath = ath_entry.get("athlete", {})
            aid = str(ath.get("id", ""))
            stats_arr = ath_entry.get("stats", [])
            if not aid or not stats_arr or len(stats_arr) != len(labels):
                continue

            smap = dict(zip(labels, stats_arr))
            pts = _safe_float(smap.get("PTS", 0))
            reb = _safe_float(smap.get("REB", 0))
            ast = _safe_float(smap.get("AST", 0))
            tpm, _ = _parse_made_attempted(smap.get("3PT", "0-0"))
            mins = _safe_float(smap.get("MIN", 0))

            live_map[aid] = {
                "live_pra": round(pts + reb + ast, 1),
                "live_pts": int(pts),
                "live_reb": int(reb),
                "live_ast": int(ast),
                "live_3pm": int(tpm),
                "live_min": int(mins),
                "starter": bool(ath_entry.get("starter", False)),
            }
    return live_map


# ---------------------------------------------------------
# MOTOR DE AJUSTE AUTOMÁTICO PARA EL PRÓXIMO PARTIDO
# ---------------------------------------------------------
def compute_next_game_contextual_projection(
    df_full: pd.DataFrame,
    player_id: str,
    team_id: str,
    roster: list[dict],
    injuries_global: dict,
    def_profiles_global: dict,
    next_game_ctx: dict | None,
    weight_recent: float = 0.40,
    season: int = 2027,
) -> dict:
    metrics_list = ["MIN", "PTS", "REB", "AST", "3PM", "PRA", "PR", "PA", "RA", "STL", "BLK", "STOCKS"]
    base_means: dict[str, float] = {}
    for m in metrics_list:
        s_all = df_full[m].astype(float)
        s_l10 = s_all.head(10)
        base_means[m] = (1.0 - weight_recent) * float(s_all.mean()) + weight_recent * float(s_l10.mean())

    if not next_game_ctx:
        return {
            "has_context": False,
            "multipliers": {m: 1.0 for m in metrics_list},
            "base_means": base_means,
            "adj_means": {m: round(base_means[m], 1) for m in metrics_list},
            "recommended_minutes": round(float(np.clip(base_means["MIN"], 8.0, 44.0)), 1),
            "rest_tag": "N/D",
            "factor_notes": ["Sin partido próximo confirmado en calendario para aplicar ajuste contextual."],
        }

    is_home = team_id == next_game_ctx["home_id"]
    opp_abbr = next_game_ctx["away_abbr"] if is_home else next_game_ctx["home_abbr"]
    loc_label = "Local" if is_home else "Visitante"
    factor_notes: list[str] = []

    loc_mult: dict[str, float] = {m: 1.0 for m in metrics_list}
    df_loc = df_full[df_full["Localía"] == loc_label]
    if len(df_loc) >= 3:
        for m in metrics_list:
            if base_means[m] > 0.2:
                ratio = float(df_loc[m].mean()) / base_means[m]
                loc_mult[m] = float(np.clip(1.0 + 0.25 * (ratio - 1.0), 0.94, 1.06))
        pra_loc_pct = (loc_mult["PRA"] - 1.0) * 100.0
        factor_notes.append(f"📍 **Localía ({loc_label}):** {pra_loc_pct:+.1f}% PRA según split histórico ({len(df_loc)} PJ)")

    opp_prof = def_profiles_global.get(opp_abbr, {})
    opp_raw_factor = float(opp_prof.get("adj_factor", 1.0)) if opp_prof else 1.0
    opp_mult: dict[str, float] = {}
    for m in metrics_list:
        if m == "MIN":
            opp_mult[m] = 1.0
        elif m in SCORING_PACE_METRICS:
            opp_mult[m] = opp_raw_factor
        else:
            opp_mult[m] = 1.0 + 0.50 * (opp_raw_factor - 1.0)

    if opp_prof:
        factor_notes.append(
            f"🛡️ **Rival ({opp_abbr} — Def #{opp_prof.get('def_rank', '?')} / Pace #{opp_prof.get('pace_rank', '?')}):** "
            f"{(opp_raw_factor - 1.0) * 100.0:+.1f}% en anotación/ritmo"
        )

    last_dt = pd.to_datetime(df_full.iloc[0]["Fecha"], errors="coerce")
    next_dt = pd.to_datetime(next_game_ctx.get("date_str"), errors="coerce")
    if pd.notna(last_dt) and pd.notna(next_dt):
        rest_days = max(0, int((next_dt - last_dt).days) - 1)
    else:
        rest_days = 1

    if rest_days == 0:
        rest_tag = "0d (Back-to-Back)"
        rest_f = 0.96
        factor_notes.append("🔋 **Fatiga Back-to-Back (0d descanso):** -4.0% ajuste por carga física")
    elif rest_days == 1:
        rest_tag = "1d (Normal)"
        rest_f = 1.00
        factor_notes.append("🔋 **Descanso Normal (1d):** 0.0% (sin penalización)")
    else:
        rest_tag = "2+d (Descansado)"
        rest_f = 1.015
        factor_notes.append("🔋 **Piernas Frescas (2+d descanso):** +1.5% recuperación")

    usage_mult: dict[str, float] = {m: 1.0 for m in metrics_list}
    out_mates = []
    for mate in roster:
        if mate["id"] == player_id:
            continue
        minj = lookup_player_injury(injuries_global, mate["id"], mate["name"])
        if minj and minj["severity"] == "out":
            out_mates.append(mate)

    if out_mates:
        with ThreadPoolExecutor(max_workers=4) as ex:
            tm_logs = list(ex.map(lambda m: _fetch_gamelog_raw(m["id"], season), out_mates[:4]))

        impactful_outs = []
        for mate, df_tm in zip(out_mates[:4], tm_logs):
            if not df_tm.empty and float(df_tm["MIN"].mean()) >= 20.0:
                impactful_outs.append((mate, df_tm, float(df_tm["MIN"].mean())))

        impactful_outs.sort(key=lambda x: x[2], reverse=True)
        for mate, df_tm, tm_mins in impactful_outs[:2]:
            tm_dates = set(df_tm["Fecha"].tolist())
            df_without = df_full[~df_full["Fecha"].isin(tm_dates)]
            df_with = df_full[df_full["Fecha"].isin(tm_dates)]

            if len(df_without) >= 2 and len(df_with) >= 2:
                for m in metrics_list:
                    w_in = float(df_with[m].mean())
                    w_out = float(df_without[m].mean())
                    if w_in > 0.2:
                        emp_ratio = w_out / w_in
                        blended_bump = float(np.clip(1.0 + 0.50 * (emp_ratio - 1.0), 0.96, 1.15))
                        usage_mult[m] *= blended_bump
                bump_pct = (usage_mult["PRA"] - 1.0) * 100.0
                factor_notes.append(
                    f"🚑 **Baja de {mate['name']} (OUT, {tm_mins:.0f}m):** {bump_pct:+.1f}% PRA histórico sin él ({len(df_without)} PJ)"
                )
            elif tm_mins >= 26.0:
                for m in ["MIN", "PTS", "AST", "PRA", "PR", "PA"]:
                    usage_mult[m] *= 1.03
                factor_notes.append(
                    f"🚑 **Baja de {mate['name']} (OUT, {tm_mins:.0f}m):** +3.0% redistribución teórica de uso"
                )

    vegas_mult: dict[str, float] = {m: 1.0 for m in metrics_list}
    ou_val = next_game_ctx.get("over_under")
    sp_val = next_game_ctx.get("spread")

    if ou_val and ou_val > 180.0:
        ou_ratio = float(np.clip(ou_val / 226.0, 0.96, 1.05))
        for m in metrics_list:
            if m != "MIN":
                vegas_mult[m] *= ou_ratio
        factor_notes.append(f"🎰 **Total Vegas ({ou_val} pts):** {(ou_ratio - 1.0) * 100.0:+.1f}% volumen esperado")

    if sp_val is not None and abs(sp_val) >= 14.0 and base_means["MIN"] >= 28.0:
        for m in metrics_list:
            vegas_mult[m] *= 0.97
        factor_notes.append(f"🚨 **Riesgo de Paliza (Spread {sp_val:+.1f}):** -3.0% cautela por posible descanso en 4° cuarto")

    total_multipliers: dict[str, float] = {}
    adj_means: dict[str, float] = {}
    for m in metrics_list:
        raw_mult = loc_mult[m] * opp_mult[m] * rest_f * usage_mult[m] * vegas_mult[m]
        clipped_mult = float(np.clip(raw_mult, 0.82, 1.25))
        total_multipliers[m] = round(clipped_mult, 4)
        adj_means[m] = round(base_means[m] * clipped_mult, 1)

    rec_mins = round(float(np.clip(adj_means["MIN"], 8.0, 44.0)), 1)

    return {
        "has_context": True,
        "opponent_abbr": opp_abbr,
        "loc_label": loc_label,
        "rest_tag": rest_tag,
        "multipliers": total_multipliers,
        "base_means": base_means,
        "adj_means": adj_means,
        "recommended_minutes": rec_mins,
        "factor_notes": factor_notes,
    }


@st.cache_data(ttl=300)
def build_daily_pra_board(
    date_yyyymmdd: str,
    event_ids_tuple: tuple[str, ...],
    season: int,
    weight_recent: float = 0.40,
) -> pd.DataFrame:
    all_games = fetch_scoreboard_by_date(date_yyyymmdd)
    if not all_games:
        return pd.DataFrame()

    target_games = [g for g in all_games if not event_ids_tuple or g["event_id"] in event_ids_tuple]
    if not target_games:
        return pd.DataFrame()

    injuries_idx = fetch_nba_injuries()
    def_profiles = fetch_team_defensive_profiles()

    active_event_ids = [g["event_id"] for g in target_games if g["state"] in {"in", "post"}]
    live_stats_by_player: dict[str, dict] = {}
    if active_event_ids:
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(ex.map(_fetch_live_boxscore_raw, active_event_ids))
            for res_dict in results:
                live_stats_by_player.update(res_dict)

    team_tasks = []
    for g in target_games:
        state_badge = (
            f"🔴 EN VIVO ({g['status_detail']})"
            if g["state"] == "in"
            else (f"✅ FINAL ({g['status_detail']})" if g["state"] == "post" else f"🕒 {g['status_detail']}")
        )
        team_tasks.append(
            {
                "team_id": g["away_id"],
                "team_abbr": g["away_abbr"],
                "team_name": g["away_name"],
                "opp_abbr": g["home_abbr"],
                "matchup": g["matchup"],
                "game_state": g["state"],
                "status_badge": state_badge,
            }
        )
        team_tasks.append(
            {
                "team_id": g["home_id"],
                "team_abbr": g["home_abbr"],
                "team_name": g["home_name"],
                "opp_abbr": g["away_abbr"],
                "matchup": g["matchup"],
                "game_state": g["state"],
                "status_badge": state_badge,
            }
        )

    unique_team_ids = list({t["team_id"] for t in team_tasks if t["team_id"]})
    rosters_by_team: dict[str, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        roster_results = list(ex.map(_fetch_roster_raw, unique_team_ids))
        for tid, plist in zip(unique_team_ids, roster_results):
            rosters_by_team[tid] = plist

    player_entries = []
    for tinfo in team_tasks:
        for p in rosters_by_team.get(tinfo["team_id"], []):
            player_entries.append({**p, **tinfo})

    if not player_entries:
        return pd.DataFrame()

    unique_player_ids = list({p["id"] for p in player_entries})
    gamelogs_by_player: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=14) as ex:
        gl_results = list(ex.map(lambda pid: _fetch_gamelog_raw(pid, season), unique_player_ids))
        for pid, df_gl in zip(unique_player_ids, gl_results):
            gamelogs_by_player[pid] = df_gl

    target_dt = pd.to_datetime(f"{date_yyyymmdd[:4]}-{date_yyyymmdd[4:6]}-{date_yyyymmdd[6:8]}", errors="coerce")

    rows = []
    for p in player_entries:
        pid = p["id"]
        df_gl = gamelogs_by_player.get(pid, pd.DataFrame())
        live_info = live_stats_by_player.get(pid)
        inj_info = lookup_player_injury(injuries_idx, pid, p["name"])

        health_label = inj_info["tag"] if inj_info else "🟢 Activo"
        is_out = bool(inj_info and inj_info["severity"] == "out")

        opp_prof = def_profiles.get(p["opp_abbr"], {})
        opp_factor = float(opp_prof.get("adj_factor", 1.0)) if opp_prof else 1.0

        if not df_gl.empty:
            games_played = len(df_gl)
            min_avg = round(float(df_gl["MIN"].mean()), 1)
            pts_avg = round(float(df_gl["PTS"].mean()), 1)
            reb_avg = round(float(df_gl["REB"].mean()), 1)
            ast_avg = round(float(df_gl["AST"].mean()), 1)
            tpm_avg = round(float(df_gl["3PM"].mean()), 1)

            last_g_dt = pd.to_datetime(df_gl.iloc[0]["Fecha"], errors="coerce")
            if pd.notna(last_g_dt) and pd.notna(target_dt):
                r_days = int((target_dt - last_g_dt).days) - 1
                rest_factor = 0.96 if r_days == 0 else (1.015 if r_days >= 2 else 1.0)
            else:
                rest_factor = 1.0

            pra_series = df_gl["PRA"].astype(float)
            pra_all = float(pra_series.mean())
            pra_l10 = float(pra_series.head(10).mean())
            pra_l5 = float(pra_series.head(5).mean())
            pra_std = _get_effective_std(pra_series, pra_all)

            pra_base = (1 - weight_recent) * pra_all + weight_recent * pra_l10
            pra_proj = pra_base * opp_factor * rest_factor
            pra_floor = max(0.0, float(norm.ppf(0.25, loc=pra_proj, scale=pra_std)))

            diff_l5 = pra_l5 - pra_all
            if pra_all > 0 and (pra_l5 >= pra_all * 1.12) and diff_l5 >= 1.0:
                trend = "🔥 En racha"
            elif pra_all > 0 and (pra_l5 <= pra_all * 0.88) and diff_l5 <= -1.0:
                trend = "❄️ A la baja"
            else:
                trend = "⚖️ Estable"
        else:
            games_played = 0
            min_avg = 0.0
            pts_avg = 0.0
            reb_avg = 0.0
            ast_avg = 0.0
            tpm_avg = 0.0
            pra_all = 0.0
            pra_l10 = 0.0
            pra_l5 = 0.0
            pra_proj = 0.0
            pra_floor = 0.0
            trend = "➖ Sin datos"

        live_pra_val = live_info["live_pra"] if live_info else np.nan
        live_detail = (
            f"{live_info['live_pts']}P / {live_info['live_reb']}R / {live_info['live_ast']}A ({live_info['live_min']}m)"
            if live_info
            else "-"
        )

        rows.append(
            {
                "Jugador": p["name"],
                "Salud": health_label,
                "_is_out": is_out,
                "Pos": p["position"],
                "Equipo": p["team_abbr"],
                "Partido": p["matchup"],
                "Estado": p["status_badge"],
                "PJ": games_played,
                "MIN": min_avg,
                "PRA Partido (Vivo/Final)": live_pra_val,
                "Detalle Partido": live_detail,
                "PRA Próx. Partido": round(pra_proj, 1),
                "PRA Temp.": round(pra_all, 1),
                "PRA L10": round(pra_l10, 1),
                "PRA L5": round(pra_l5, 1),
                "Piso PRA (75%)": round(pra_floor, 1),
                "PTS": pts_avg,
                "REB": reb_avg,
                "AST": ast_avg,
                "3PM": tpm_avg,
                "Tendencia": trend,
            }
        )

    df_board = pd.DataFrame(rows)
    if df_board.empty:
        return df_board

    df_board = df_board.sort_values(
        by=["PRA Partido (Vivo/Final)", "PRA Próx. Partido", "PRA Temp."],
        ascending=[False, False, False],
        na_position="last",
    ).reset_index(drop=True)
    return df_board


@st.cache_data(ttl=300)
def build_expert_2_per_game_picks(
    date_yyyymmdd: str,
    season: int,
    weight_recent: float = 0.40,
    min_minutes: float = 22.0,
    allowed_metrics: tuple[str, ...] = ("PTS", "REB", "AST", "3PM", "PRA", "PR", "PA", "RA", "STOCKS"),
) -> pd.DataFrame:
    games = fetch_scoreboard_by_date(date_yyyymmdd)
    if not games:
        return pd.DataFrame()

    injuries_idx = fetch_nba_injuries()
    def_profiles = fetch_team_defensive_profiles()

    unique_team_ids = list({g["away_id"] for g in games} | {g["home_id"] for g in games})
    rosters_by_team: dict[str, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        for tid, plist in zip(unique_team_ids, ex.map(_fetch_roster_raw, unique_team_ids)):
            rosters_by_team[tid] = plist

    all_player_ids = list({
        p["id"]
        for tid in unique_team_ids
        for p in rosters_by_team.get(tid, [])
    })

    gamelogs_by_player: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=14) as ex:
        gl_results = list(ex.map(lambda pid: _fetch_gamelog_raw(pid, season), all_player_ids))
        for pid, df_gl in zip(all_player_ids, gl_results):
            gamelogs_by_player[pid] = df_gl

    target_dt = pd.to_datetime(
        f"{date_yyyymmdd[:4]}-{date_yyyymmdd[4:6]}-{date_yyyymmdd[6:8]}", errors="coerce"
    )

    all_candidate_lines = {
        "PTS": [9.5, 11.5, 13.5, 15.5, 17.5, 19.5, 21.5, 24.5, 27.5, 29.5],
        "REB": [3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 11.5],
        "AST": [2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5],
        "3PM": [0.5, 1.5, 2.5, 3.5],
        "STOCKS": [1.5, 2.5],
        "PRA": [14.5, 18.5, 22.5, 25.5, 29.5, 34.5, 39.5, 44.5],
        "PR": [12.5, 15.5, 18.5, 21.5, 24.5, 27.5, 31.5],
        "PA": [12.5, 15.5, 18.5, 21.5, 24.5, 27.5, 31.5],
        "RA": [6.5, 8.5, 10.5, 12.5, 14.5, 17.5],
    }

    candidate_lines = {
        m: lines for m, lines in all_candidate_lines.items() if m in allowed_metrics
    }

    specialty_weight = {
        "PTS": 1.5,
        "REB": 1.5,
        "AST": 1.5,
        "3PM": 1.2,
        "STOCKS": 1.0,
        "PR": 0.5,
        "PA": 0.5,
        "RA": 0.5,
        "PRA": 0.0,
    }

    expert_selections = []

    for g in games:
        sides = [
            {
                "team_id": g["away_id"],
                "team_abbr": g["away_abbr"],
                "opp_abbr": g["home_abbr"],
                "loc_label": "Visitante",
            },
            {
                "team_id": g["home_id"],
                "team_abbr": g["home_abbr"],
                "opp_abbr": g["away_abbr"],
                "loc_label": "Local",
            },
        ]

        for side in sides:
            team_roster = rosters_by_team.get(side["team_id"], [])
            opp_prof = def_profiles.get(side["opp_abbr"], {})
            opp_raw_factor = float(opp_prof.get("adj_factor", 1.0)) if opp_prof else 1.0
            def_rank = opp_prof.get("def_rank", "?")
            pace_rank = opp_prof.get("pace_rank", "?")

            ou_val = g.get("over_under")
            sp_val = g.get("spread")
            ou_mult = float(np.clip(ou_val / 226.0, 0.96, 1.05)) if (ou_val and ou_val > 180.0) else 1.0

            best_team_candidate = None

            for p in team_roster:
                pid = p["id"]
                inj = lookup_player_injury(injuries_idx, pid, p["name"])
                if inj and (inj["severity"] == "out" or "doubt" in str(inj["status"]).lower()):
                    continue

                df_gl = gamelogs_by_player.get(pid, pd.DataFrame())
                if df_gl.empty or len(df_gl) < 5:
                    continue

                min_l10 = float(df_gl["MIN"].head(10).mean())
                if min_l10 < min_minutes:
                    continue

                blowout_mult = (
                    0.97 if (sp_val is not None and abs(sp_val) >= 14.0 and min_l10 >= 28.0) else 1.0
                )

                last_dt = pd.to_datetime(df_gl.iloc[0]["Fecha"], errors="coerce")
                if pd.notna(last_dt) and pd.notna(target_dt):
                    r_days = max(0, int((target_dt - last_dt).days) - 1)
                else:
                    r_days = 1
                rest_mult = 0.96 if r_days == 0 else (1.015 if r_days >= 2 else 1.0)
                rest_txt = "0d B2B" if r_days == 0 else ("1d Normal" if r_days == 1 else "2+d Desc.")

                df_loc = df_gl[df_gl["Localía"] == side["loc_label"]]

                for metric, lines in candidate_lines.items():
                    s_all = df_gl[metric].astype(float)
                    mean_all = float(s_all.mean())
                    mean_l10 = float(s_all.head(10).mean())
                    mean_l5 = float(s_all.head(5).mean())

                    if mean_all <= 0.4:
                        continue

                    loc_mult = 1.0
                    if len(df_loc) >= 3 and mean_all > 0.2:
                        ratio = float(df_loc[metric].mean()) / mean_all
                        loc_mult = float(np.clip(1.0 + 0.25 * (ratio - 1.0), 0.94, 1.06))

                    opp_m = opp_raw_factor if metric in SCORING_PACE_METRICS else (1.0 + 0.50 * (opp_raw_factor - 1.0))
                    total_mult = float(np.clip(loc_mult * opp_m * rest_mult * ou_mult * blowout_mult, 0.85, 1.22))

                    for line in lines:
                        if line > mean_all * 1.08 or line < mean_all * 0.72:
                            continue

                        sim = calculate_prop_probabilities(
                            df_gl,
                            metric,
                            line,
                            weight_recent=weight_recent,
                            context_multiplier=total_mult,
                        )

                        prob_m = sim["prob_over"]
                        hr_l10 = sim["hit_rate_l10"]
                        hr_all = sim["hit_rate_all"]

                        if prob_m < 60.0 or prob_m > 88.0 or hr_l10 < 60.0:
                            continue

                        momentum_bonus = 2.0 if mean_l5 >= mean_all else -1.5
                        spec_bonus = specialty_weight.get(metric, 0.0)
                        expert_score = (
                            (0.42 * prob_m)
                            + (0.33 * hr_l10)
                            + (0.25 * hr_all)
                            + momentum_bonus
                            + spec_bonus
                        )

                        if (best_team_candidate is None) or (expert_score > best_team_candidate["_score"]):
                            razones = [
                                f"Def #{def_rank} / Pace #{pace_rank}",
                                f"Ajuste ctx {(total_mult - 1.0) * 100:+.1f}%",
                                rest_txt,
                            ]
                            if inj:
                                razones.append(f"⚠️ {inj['status']}")

                            cat_es = METRIC_SPANISH_NAMES.get(metric, metric)
                            best_team_candidate = {
                                "_score": expert_score,
                                "Partido": g["matchup"],
                                "Horario / Estado": g["status_detail"],
                                "Equipo": side["team_abbr"],
                                "Jugador": p["name"],
                                "Pos": p["position"],
                                "Salud": inj["tag"] if inj else "🟢 Activo",
                                "Categoría": cat_es,
                                "Pick Recomendado": f"Over {line} {metric} ({cat_es})",
                                "_metric": metric,
                                "_line": line,
                                "Proy. Ajustada": sim["projected_mean"],
                                "Prom. Temp / L10": f"{round(mean_all, 1)} / {round(mean_l10, 1)}",
                                "Prob. Modelo (%)": prob_m,
                                "Hit Rate L10 (%)": hr_l10,
                                "Hit Rate Temp (%)": hr_all,
                                "Cuota Justa": sim["fair_odds_over"],
                                "Índice Confianza": round(expert_score, 1),
                                "Factores Clave": " • ".join(razones),
                            }

            if best_team_candidate is not None:
                expert_selections.append(best_team_candidate)

    if not expert_selections:
        return pd.DataFrame()

    df_out = pd.DataFrame(expert_selections)
    return df_out.reset_index(drop=True)


@st.cache_data(ttl=300)
def build_daily_3pm_board(
    date_yyyymmdd: str,
    event_ids_tuple: tuple[str, ...],
    season: int,
    weight_recent: float = 0.40,
) -> pd.DataFrame:
    all_games = fetch_scoreboard_by_date(date_yyyymmdd)
    if not all_games:
        return pd.DataFrame()

    target_games = [g for g in all_games if not event_ids_tuple or g["event_id"] in event_ids_tuple]
    if not target_games:
        return pd.DataFrame()

    injuries_idx = fetch_nba_injuries()
    def_profiles = fetch_team_defensive_profiles()

    active_event_ids = [g["event_id"] for g in target_games if g["state"] in {"in", "post"}]
    live_stats_by_player: dict[str, dict] = {}
    if active_event_ids:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for res_dict in ex.map(_fetch_live_boxscore_raw, active_event_ids):
                live_stats_by_player.update(res_dict)

    team_tasks = []
    for g in target_games:
        team_tasks.append({
            "team_id": g["away_id"],
            "team_abbr": g["away_abbr"],
            "opp_abbr": g["home_abbr"],
            "rival_lbl": f"@ {g['home_abbr']}",
            "matchup": g["matchup"],
        })
        team_tasks.append({
            "team_id": g["home_id"],
            "team_abbr": g["home_abbr"],
            "opp_abbr": g["away_abbr"],
            "rival_lbl": f"vs {g['away_abbr']}",
            "matchup": g["matchup"],
        })

    unique_team_ids = list({t["team_id"] for t in team_tasks if t["team_id"]})
    rosters_by_team: dict[str, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        for tid, plist in zip(unique_team_ids, ex.map(_fetch_roster_raw, unique_team_ids)):
            rosters_by_team[tid] = plist

    player_entries = [
        {**p, **tinfo}
        for tinfo in team_tasks
        for p in rosters_by_team.get(tinfo["team_id"], [])
    ]
    if not player_entries:
        return pd.DataFrame()

    unique_player_ids = list({p["id"] for p in player_entries})
    gamelogs_by_player: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=14) as ex:
        gl_results = list(ex.map(lambda pid: _fetch_gamelog_raw(pid, season), unique_player_ids))
        for pid, df_gl in zip(unique_player_ids, gl_results):
            gamelogs_by_player[pid] = df_gl

    target_dt = pd.to_datetime(f"{date_yyyymmdd[:4]}-{date_yyyymmdd[4:6]}-{date_yyyymmdd[6:8]}", errors="coerce")
    rows = []

    for p in player_entries:
        pid = p["id"]
        df_gl = gamelogs_by_player.get(pid, pd.DataFrame())
        if df_gl.empty or len(df_gl) < 3:
            continue

        inj_info = lookup_player_injury(injuries_idx, pid, p["name"])
        health_label = inj_info["tag"] if inj_info else "🟢 Activo"
        is_out = bool(inj_info and inj_info["severity"] == "out")

        opp_prof = def_profiles.get(p["opp_abbr"], {})
        opp_factor = float(opp_prof.get("adj_factor", 1.0)) if opp_prof else 1.0

        last_g_dt = pd.to_datetime(df_gl.iloc[0]["Fecha"], errors="coerce")
        if pd.notna(last_g_dt) and pd.notna(target_dt):
            r_days = int((target_dt - last_g_dt).days) - 1
            rest_factor = 0.96 if r_days == 0 else (1.015 if r_days >= 2 else 1.0)
        else:
            rest_factor = 1.0

        s_3pm = df_gl["3PM"].astype(float)
        s_3pa = df_gl["3PA"].astype(float)
        s_min = df_gl["MIN"].astype(float)

        prom_temp = float(s_3pm.mean())
        prom_l10 = float(s_3pm.head(10).mean())
        prom_l5 = float(s_3pm.head(5).mean())
        min_l10 = float(s_min.head(10).mean())
        tpa_l10 = float(s_3pa.head(10).mean())
        pct_3p = (float(s_3pm.sum()) / float(s_3pa.sum()) * 100.0) if float(s_3pa.sum()) > 0 else 0.0

        lambda_base = (1.0 - weight_recent) * prom_temp + weight_recent * prom_l10
        lambda_adj = max(lambda_base * opp_factor * rest_factor, 0.01)

        p_1 = round((1.0 - poisson.cdf(0, lambda_adj)) * 100.0, 1)
        p_2 = round((1.0 - poisson.cdf(1, lambda_adj)) * 100.0, 1)
        p_3 = round((1.0 - poisson.cdf(2, lambda_adj)) * 100.0, 1)
        p_4 = round((1.0 - poisson.cdf(3, lambda_adj)) * 100.0, 1)

        l10_arr = s_3pm.head(10)
        hr10_1 = round(float((l10_arr >= 1).mean() * 100.0), 0)
        hr10_2 = round(float((l10_arr >= 2).mean() * 100.0), 0)
        hr10_3 = round(float((l10_arr >= 3).mean() * 100.0), 0)
        hr10_4 = round(float((l10_arr >= 4).mean() * 100.0), 0)

        racha_l5 = " - ".join(str(int(x)) for x in s_3pm.head(5).tolist())
        live_info = live_stats_by_player.get(pid)
        live_3pm = live_info["live_3pm"] if live_info else np.nan

        rows.append({
            "Jugador": p["name"],
            "Salud": health_label,
            "_is_out": is_out,
            "Equipo": p["team_abbr"],
            "Rival": p["rival_lbl"],
            "Partido": p["matchup"],
            "3PM Vivo/Final": live_3pm,
            "MIN (L10)": round(min_l10, 1),
            "3PA (L10)": round(tpa_l10, 1),
            "3P% Temp": round(pct_3p, 1),
            "Prom L5": round(prom_l5, 2),
            "Prom L10": round(prom_l10, 2),
            "λ Proy. 3PM": round(lambda_adj, 2),
            "Racha L5 (3PM)": racha_l5,
            "Prob 1+ (%)": p_1,
            "HR L10 (1+)": hr10_1,
            "Prob 2+ (%)": p_2,
            "HR L10 (2+)": hr10_2,
            "Prob 3+ (%)": p_3,
            "HR L10 (3+)": hr10_3,
            "Prob 4+ (%)": p_4,
            "HR L10 (4+)": hr10_4,
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------
# EXTRACCIÓN DE CUOTAS DE PLAYER PROPS (THE ODDS API v4 + NO-VIG)
# ---------------------------------------------------------
@st.cache_data(ttl=1800)
def fetch_odds_api_events(api_key: str) -> tuple[list[dict], str | None]:
    url = "https://api.the-odds-api.com/v4/sports/basketball/nba/events"
    try:
        resp = requests.get(url, params={"apiKey": api_key}, timeout=15)
        if resp.status_code == 401:
            return [], "API Key inválida o sin autorización en The Odds API."
        if resp.status_code == 429:
            return [], "Límite de peticiones alcanzado en The Odds API."
        resp.raise_for_status()
        remaining = resp.headers.get("x-requests-remaining", "?")
        return resp.json(), f"OK (Peticiones restantes: {remaining})"
    except requests.RequestException as exc:
        return [], f"Error de conexión con The Odds API: {exc}"


@st.cache_data(ttl=1800)
def fetch_event_player_props(api_key: str, event_id: str, regions: str = "us,eu") -> tuple[dict, str]:
    url = f"https://api.the-odds-api.com/v4/sports/basketball/nba/events/{event_id}/odds"
    markets_str = ",".join(ODDS_MARKET_MAP.keys())
    params = {
        "apiKey": api_key,
        "regions": regions,
        "markets": markets_str,
        "oddsFormat": "decimal",
    }
    try:
        resp = requests.get(url, params=params, timeout=20)
        if resp.status_code != 200:
            return {}, f"Error HTTP {resp.status_code}: {resp.text[:160]}"
        remaining = resp.headers.get("x-requests-remaining", "?")
        return resp.json(), f"Peticiones restantes en el mes: {remaining}"
    except requests.RequestException as exc:
        return {}, f"Error de red: {exc}"


def parse_and_scan_player_odds(
    event_odds_json: dict,
    player_name: str,
    df_player: pd.DataFrame,
    weight_recent: float = 0.40,
    multipliers_map: dict[str, float] | None = None,
) -> pd.DataFrame:
    target_norm = _normalize_text(player_name)
    bookmakers = event_odds_json.get("bookmakers", [])
    rows = []

    for book in bookmakers:
        book_title = book.get("title", book.get("key", "Casa"))
        for mkt in book.get("markets", []):
            mkt_key = mkt.get("key", "")
            if mkt_key not in ODDS_MARKET_MAP:
                continue
            metric_col, metric_label = ODDS_MARKET_MAP[mkt_key]
            if metric_col not in df_player.columns:
                continue

            mult = multipliers_map.get(metric_col, 1.0) if multipliers_map else 1.0

            paired_lines: dict[float, dict[str, float]] = {}
            for outcome in mkt.get("outcomes", []):
                desc_norm = _normalize_text(outcome.get("description", ""))
                if not desc_norm or (target_norm != desc_norm and target_norm not in desc_norm):
                    continue
                side = outcome.get("name", "")
                line = outcome.get("point")
                price = outcome.get("price")
                if line is None or price is None or side not in {"Over", "Under"}:
                    continue
                paired_lines.setdefault(float(line), {})[side] = float(price)

            for line_val, sides_dict in paired_lines.items():
                sim = calculate_prop_probabilities(
                    df_player,
                    metric_col,
                    line_val,
                    weight_recent=weight_recent,
                    context_multiplier=mult,
                )

                has_both = ("Over" in sides_dict) and ("Under" in sides_dict)
                if has_both:
                    nv = compute_no_vig_pair(sides_dict["Over"], sides_dict["Under"])
                else:
                    nv = None

                for side, odds_val in sides_dict.items():
                    model_prob = sim["prob_over"] if side == "Over" else sim["prob_under"]
                    fair_odds = sim["fair_odds_over"] if side == "Over" else sim["fair_odds_under"]
                    hr_all = sim["hit_rate_all"] if side == "Over" else round(100.0 - sim["hit_rate_all"], 1)
                    hr_l10 = sim["hit_rate_l10"] if side == "Over" else round(100.0 - sim["hit_rate_l10"], 1)

                    val_metrics = evaluate_bet_value(model_prob, odds_val)

                    if nv is not None:
                        novig_prob = nv["novig_prob_over"] if side == "Over" else nv["novig_prob_under"]
                        vig_str = f"{nv['vig_pct']}%"
                        edge_novig = round(model_prob - novig_prob, 1)
                    else:
                        novig_prob = val_metrics["implied_prob"]
                        vig_str = "N/D"
                        edge_novig = val_metrics["edge_pct"]

                    if val_metrics["ev_pct"] >= 6.0 and edge_novig >= 3.5 and model_prob >= 50.0:
                        signal = "🔥 ERROR CLARO (Prob. Alta + EV+)"
                    elif val_metrics["ev_pct"] > 0.0 and model_prob >= 45.0:
                        signal = "✅ VALOR SÓLIDO (EV+ Realista)"
                    elif val_metrics["ev_pct"] > 0.0:
                        signal = "⚠️ LONGSHOT EV+ (Alta Varianza)"
                    else:
                        signal = "⚪ Sin Valor (EV-)"

                    rows.append(
                        {
                            "Señal": signal,
                            "Casa": book_title,
                            "Mercado": metric_label,
                            "Selección": f"{side} {line_val}",
                            "Proy. Modelo": sim["projected_mean"],
                            "Cuota Casa": round(odds_val, 2),
                            "Cuota Justa": fair_odds,
                            "Prob. Modelo (%)": model_prob,
                            "Prob. No-Vig (%)": novig_prob,
                            "Vig Casa": vig_str,
                            "Edge Real (%)": edge_novig,
                            "EV (%)": val_metrics["ev_pct"],
                            "Calidad EV": val_metrics["ev_quality_score"],
                            "Hit Rate Temp (%)": hr_all,
                            "Hit Rate L10 (%)": hr_l10,
                            "Stake Kelly (%)": val_metrics["kelly_quarter_pct"],
                        }
                    )

    if not rows:
        return pd.DataFrame()

    df_res = pd.DataFrame(rows)
    df_res = df_res.sort_values(by=["Calidad EV", "EV (%)", "Edge Real (%)"], ascending=False).reset_index(drop=True)
    return df_res


# ---------------------------------------------------------
# CÁLCULOS ESTADÍSTICOS, PROYECCIONES, LOGROS Y MONTE CARLO
# ---------------------------------------------------------
def _get_effective_std(series: pd.Series, mean_val: float) -> float:
    raw_std = float(series.std(ddof=1)) if len(series) > 1 else np.nan
    if pd.notna(raw_std) and raw_std > 0:
        return max(raw_std, 0.75)
    return max(mean_val * 0.25, 1.0)


def calculate_prop_probabilities(
    df: pd.DataFrame,
    metric: str,
    line: float,
    weight_recent: float = 0.40,
    context_multiplier: float = 1.0,
) -> dict:
    series_all = df[metric].astype(float)
    series_l10 = series_all.head(10)
    series_l5 = series_all.head(5)

    mean_all = float(series_all.mean())
    effective_std = _get_effective_std(series_all, mean_all)
    mean_l10 = float(series_l10.mean())
    mean_l5 = float(series_l5.mean())

    base_projected = (1 - weight_recent) * mean_all + weight_recent * mean_l10
    projected_mean = base_projected * context_multiplier

    prob_over_norm = float(1 - norm.cdf(line, loc=projected_mean, scale=effective_std))
    threshold_int = int(np.floor(line))
    prob_over_pois = float(1 - poisson.cdf(threshold_int, mu=max(projected_mean, 0.01)))

    prob_over = prob_over_pois if metric in DISCRETE_METRICS else prob_over_norm
    prob_over = float(np.clip(prob_over, 0.001, 0.999))
    prob_under = 1.0 - prob_over

    hit_rate_all = float((series_all > line).mean() * 100)
    hit_rate_l10 = float((series_l10 > line).mean() * 100)
    hit_rate_l5 = float((series_l5 > line).mean() * 100)

    fair_odds_over = round(1 / prob_over, 2) if prob_over > 0.01 else 99.0
    fair_odds_under = round(1 / prob_under, 2) if prob_under > 0.01 else 99.0

    return {
        "base_mean": round(base_projected, 2),
        "projected_mean": round(projected_mean, 2),
        "mean_all": round(mean_all, 2),
        "mean_l10": round(mean_l10, 2),
        "mean_l5": round(mean_l5, 2),
        "std_all": round(effective_std, 2),
        "hit_rate_all": round(hit_rate_all, 1),
        "hit_rate_l10": round(hit_rate_l10, 1),
        "hit_rate_l5": round(hit_rate_l5, 1),
        "prob_over": round(prob_over * 100, 1),
        "prob_under": round(prob_under * 100, 1),
        "fair_odds_over": fair_odds_over,
        "fair_odds_under": fair_odds_under,
        "model_used": "Poisson" if metric in DISCRETE_METRICS else "Normal Ponderado",
    }


def run_monte_carlo_minutes_sim(
    df: pd.DataFrame,
    metric: str,
    target_line: float,
    projected_minutes: float,
    weight_recent: float = 0.40,
    n_sims: int = 10000,
    rate_multiplier: float = 1.0,
) -> dict:
    valid_df = df[df["MIN"] > 0].copy()
    if valid_df.empty:
        valid_df = df.copy()

    rates_all = valid_df[metric].astype(float) / valid_df["MIN"].replace(0, 1).astype(float)
    rates_l10 = rates_all.head(10)

    rate_mean_all = float(rates_all.mean())
    rate_mean_l10 = float(rates_l10.mean())
    proj_rate = ((1 - weight_recent) * rate_mean_all + weight_recent * rate_mean_l10) * rate_multiplier
    rate_std = float(rates_all.std(ddof=1)) if len(rates_all) > 1 else max(proj_rate * 0.25, 0.05)
    if pd.isna(rate_std) or rate_std <= 0:
        rate_std = max(proj_rate * 0.25, 0.05)

    min_std = float(valid_df["MIN"].std(ddof=1)) if len(valid_df) > 1 else 3.5
    if pd.isna(min_std) or min_std <= 0:
        min_std = 3.5
    min_std = min(min_std, 6.0)

    rng = np.random.default_rng(42)
    sim_mins = np.clip(rng.normal(loc=projected_minutes, scale=min_std, size=n_sims), 0.0, 48.0)

    if metric in DISCRETE_METRICS:
        lambdas = np.maximum(sim_mins * proj_rate, 0.01)
        sim_outcomes = rng.poisson(lam=lambdas).astype(float)
    else:
        sim_rates = np.maximum(rng.normal(loc=proj_rate, scale=rate_std, size=n_sims), 0.0)
        sim_outcomes = sim_mins * sim_rates

    prob_over = float((sim_outcomes > target_line).mean() * 100.0)
    prob_under = 100.0 - prob_over

    return {
        "rate_per_min": round(proj_rate, 3),
        "two_stage_mean": round(projected_minutes * proj_rate, 1),
        "mc_mean": round(float(np.mean(sim_outcomes)), 1),
        "mc_median": round(float(np.median(sim_outcomes)), 1),
        "p10": round(float(np.percentile(sim_outcomes, 10)), 1),
        "p90": round(float(np.percentile(sim_outcomes, 90)), 1),
        "prob_over": round(prob_over, 1),
        "prob_under": round(prob_under, 1),
        "fair_odds_over": round(100.0 / prob_over, 2) if prob_over > 1.0 else 99.0,
        "fair_odds_under": round(100.0 / prob_under, 2) if prob_under > 1.0 else 99.0,
        "samples": sim_outcomes,
    }


def generate_player_expectations(
    df: pd.DataFrame,
    weight_recent: float = 0.40,
    multipliers_map: dict[str, float] | None = None,
) -> pd.DataFrame:
    categories = [
        ("PTS", "Puntos (PTS)"),
        ("REB", "Rebotes (REB)"),
        ("AST", "Asistencias (AST)"),
        ("3PM", "Triples Anotados (3PM)"),
        ("PRA", "Puntos + Rebotes + Asist. (PRA)"),
        ("PR", "Puntos + Rebotes (PR)"),
        ("PA", "Puntos + Asistencias (PA)"),
        ("RA", "Rebotes + Asistencias (RA)"),
        ("STL", "Robos (STL)"),
        ("BLK", "Tapones (BLK)"),
        ("STOCKS", "Robos + Tapones (STOCKS)"),
    ]

    records = []
    for col, label in categories:
        s_all = df[col].astype(float)
        s_l10 = s_all.head(10)
        s_l5 = s_all.head(5)

        mean_all = float(s_all.mean())
        mean_l10 = float(s_l10.mean())
        mean_l5 = float(s_l5.mean())
        std_val = _get_effective_std(s_all, mean_all)

        base_proj = (1 - weight_recent) * mean_all + weight_recent * mean_l10
        mult = multipliers_map.get(col, 1.0) if multipliers_map else 1.0
        next_proj = base_proj * mult
        adj_pct_str = f"{(mult - 1.0) * 100.0:+.1f}%"

        if col in DISCRETE_METRICS:
            floor_val = float(poisson.ppf(0.25, mu=max(next_proj, 0.01)))
            ceil_val = float(poisson.ppf(0.75, mu=max(next_proj, 0.01)))
        else:
            floor_val = max(0.0, float(norm.ppf(0.25, loc=next_proj, scale=std_val)))
            ceil_val = max(floor_val, float(norm.ppf(0.75, loc=next_proj, scale=std_val)))

        diff_l5 = mean_l5 - mean_all
        if mean_all > 0 and (mean_l5 >= mean_all * 1.12) and diff_l5 >= 0.4:
            trend = "🔥 En racha"
        elif mean_all > 0 and (mean_l5 <= mean_all * 0.88) and diff_l5 <= -0.4:
            trend = "❄️ A la baja"
        else:
            trend = "⚖️ Estable"

        records.append(
            {
                "Categoría": label,
                "Prom. Temp": round(mean_all, 1),
                "Últ. 10": round(mean_l10, 1),
                "Proy. Base": round(base_proj, 1),
                "Ajuste Contexto": adj_pct_str,
                "Proy. Próx. Partido": round(next_proj, 1),
                "Piso Seguro (75%)": round(floor_val, 1),
                "Techo Probable (25%)": round(ceil_val, 1),
                "Tendencia": trend,
            }
        )

    return pd.DataFrame(records)


def calculate_milestones_analysis(
    df: pd.DataFrame,
    weight_recent: float = 0.40,
    multipliers_map: dict[str, float] | None = None,
) -> pd.DataFrame:
    milestone_specs = [
        ("Puntos", "10+ Puntos", "PTS", 10),
        ("Puntos", "15+ Puntos", "PTS", 15),
        ("Puntos", "20+ Puntos", "PTS", 20),
        ("Puntos", "25+ Puntos", "PTS", 25),
        ("Puntos", "30+ Puntos", "PTS", 30),
        ("Puntos", "35+ Puntos", "PTS", 35),
        ("Rebotes", "4+ Rebotes", "REB", 4),
        ("Rebotes", "6+ Rebotes", "REB", 6),
        ("Rebotes", "8+ Rebotes", "REB", 8),
        ("Rebotes", "10+ Rebotes", "REB", 10),
        ("Rebotes", "12+ Rebotes", "REB", 12),
        ("Asistencias", "4+ Asistencias", "AST", 4),
        ("Asistencias", "6+ Asistencias", "AST", 6),
        ("Asistencias", "8+ Asistencias", "AST", 8),
        ("Asistencias", "10+ Asistencias", "AST", 10),
        ("Triples", "1+ Triple Anotado (3PM)", "3PM", 1),
        ("Triples", "2+ Triples Anotados (3PM)", "3PM", 2),
        ("Triples", "3+ Triples Anotados (3PM)", "3PM", 3),
        ("Triples", "4+ Triples Anotados (3PM)", "3PM", 4),
        ("Triples", "5+ Triples Anotados (3PM)", "3PM", 5),
        ("Combinadas y Defensa", "20+ Pts+Reb+Ast (PRA)", "PRA", 20),
        ("Combinadas y Defensa", "25+ Pts+Reb+Ast (PRA)", "PRA", 25),
        ("Combinadas y Defensa", "30+ Pts+Reb+Ast (PRA)", "PRA", 30),
        ("Combinadas y Defensa", "40+ Pts+Reb+Ast (PRA)", "PRA", 40),
        ("Combinadas y Defensa", "1+ Robo (STL)", "STL", 1),
        ("Combinadas y Defensa", "1+ Tapón (BLK)", "BLK", 1),
        ("Combinadas y Defensa", "2+ Robos+Tapones (STOCKS)", "STOCKS", 2),
    ]

    rows = []
    for group, label, col, target in milestone_specs:
        line_equiv = target - 0.5
        mult = multipliers_map.get(col, 1.0) if multipliers_map else 1.0
        res = calculate_prop_probabilities(
            df, col, line_equiv, weight_recent=weight_recent, context_multiplier=mult
        )
        prob = res["prob_over"]

        if prob < 4.0 and res["hit_rate_all"] == 0.0:
            continue

        if prob >= 75.0:
            verdict = "🟢 Muy Probable"
        elif prob >= 55.0:
            verdict = "🟡 Probable"
        elif prob >= 35.0:
            verdict = "🟠 Moderado"
        else:
            verdict = "🔴 Difícil"

        rows.append(
            {
                "Categoría": group,
                "Logro / Hito": label,
                "Probabilidad (%)": prob,
                "Hit Rate Temp (%)": res["hit_rate_all"],
                "Hit Rate L10 (%)": res["hit_rate_l10"],
                "Hit Rate L5 (%)": res["hit_rate_l5"],
                "Cuota Justa": res["fair_odds_over"],
                "Nivel": verdict,
            }
        )

    m_pts = multipliers_map.get("PTS", 1.0) if multipliers_map else 1.0
    m_reb = multipliers_map.get("REB", 1.0) if multipliers_map else 1.0
    m_ast = multipliers_map.get("AST", 1.0) if multipliers_map else 1.0

    prob_10_pts = calculate_prop_probabilities(df, "PTS", 9.5, weight_recent, m_pts)["prob_over"] / 100.0
    prob_10_reb = calculate_prop_probabilities(df, "REB", 9.5, weight_recent, m_reb)["prob_over"] / 100.0
    prob_10_ast = calculate_prop_probabilities(df, "AST", 9.5, weight_recent, m_ast)["prob_over"] / 100.0

    p_dd_theo = (
        prob_10_pts * prob_10_reb * (1 - prob_10_ast)
        + prob_10_pts * prob_10_ast * (1 - prob_10_reb)
        + prob_10_reb * prob_10_ast * (1 - prob_10_pts)
        + prob_10_pts * prob_10_reb * prob_10_ast
    )
    p_td_theo = prob_10_pts * prob_10_reb * prob_10_ast

    for special_col, special_name, p_theo in [
        ("DD", "Doble-Doble (2+ cats en 10+)", p_dd_theo),
        ("TD", "Triple-Doble (3+ cats en 10+)", p_td_theo),
    ]:
        hr_all = float(df[special_col].mean() * 100)
        hr_l10 = float(df[special_col].head(10).mean() * 100)
        hr_l5 = float(df[special_col].head(5).mean() * 100)
        emp_weighted = (1 - weight_recent) * (hr_all / 100.0) + weight_recent * (hr_l10 / 100.0)
        blended_prob = round(float(np.clip((0.5 * emp_weighted + 0.5 * p_theo) * 100, 0.1, 99.0)), 1)

        if blended_prob >= 75.0:
            verdict = "🟢 Muy Probable"
        elif blended_prob >= 55.0:
            verdict = "🟡 Probable"
        elif blended_prob >= 35.0:
            verdict = "🟠 Moderado"
        else:
            verdict = "🔴 Difícil"

        rows.append(
            {
                "Categoría": "Especiales (DD / TD)",
                "Logro / Hito": special_name,
                "Probabilidad (%)": blended_prob,
                "Hit Rate Temp (%)": round(hr_all, 1),
                "Hit Rate L10 (%)": round(hr_l10, 1),
                "Hit Rate L5 (%)": round(hr_l5, 1),
                "Cuota Justa": round(100.0 / blended_prob, 2) if blended_prob > 1.0 else 99.0,
                "Nivel": verdict,
            }
        )

    df_milestones = pd.DataFrame(rows)
    if not df_milestones.empty:
        df_milestones = df_milestones.sort_values(
            by=["Probabilidad (%)", "Hit Rate L10 (%)"], ascending=False
        ).reset_index(drop=True)
    return df_milestones


@st.cache_data(ttl=1800)
def build_team_correlation_matrix(
    team_id: str,
    roster_tuple: tuple[tuple[str, str], ...],
    season: int,
    metric: str = "PRA",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    player_ids = [r[0] for r in roster_tuple]
    player_names = {r[0]: r[1] for r in roster_tuple}

    gamelogs: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        results = list(ex.map(lambda pid: _fetch_gamelog_raw(pid, season), player_ids))
        for pid, df_gl in zip(player_ids, results):
            if not df_gl.empty and len(df_gl) >= 5:
                gamelogs[pid] = df_gl

    if len(gamelogs) < 2:
        return pd.DataFrame(), pd.DataFrame()

    ranked_pids = sorted(
        gamelogs.keys(),
        key=lambda pid: float(gamelogs[pid]["MIN"].mean()),
        reverse=True,
    )[:6]

    merged = None
    for pid in ranked_pids:
        sub = gamelogs[pid][["Fecha", metric]].rename(columns={metric: player_names[pid]})
        if merged is None:
            merged = sub
        else:
            merged = pd.merge(merged, sub, on="Fecha", how="inner")

    if merged is None or len(merged) < 4:
        return pd.DataFrame(), pd.DataFrame()

    value_df = merged.drop(columns=["Fecha"])
    corr_mat = value_df.corr().round(2)

    pairs = []
    cols = list(corr_mat.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c_val = float(corr_mat.iloc[i, j])
            if pd.isna(c_val):
                continue
            p1, p2 = cols[i], cols[j]
            m1 = float(value_df[p1].mean())
            m2 = float(value_df[p2].mean())
            high_mask = value_df[p1] > m1
            cond_m2 = float(value_df.loc[high_mask, p2].mean()) if high_mask.any() else m2
            diff_m2 = round(cond_m2 - m2, 1)

            if c_val >= 0.25:
                rel = "🟢 Sinergia Positiva (SGP)"
            elif c_val <= -0.25:
                rel = "🔴 Canibalización (Inversa)"
            else:
                rel = "⚪ Independiente"

            pairs.append(
                {
                    "Jugador A": p1,
                    "Jugador B": p2,
                    f"Correlación ({metric})": c_val,
                    "Relación SGP": rel,
                    f"Efecto en {p2} si {p1} supera media": f"{diff_m2:+.1f} {metric}",
                    "Juegos Juntos": len(value_df),
                }
            )

    df_pairs = pd.DataFrame(pairs).sort_values(by=f"Correlación ({metric})", ascending=False).reset_index(drop=True)
    return corr_mat, df_pairs


# ---------------------------------------------------------
# BITÁCORA DE PICKS EV+ (SESSION STATE + CSV PERSISTENCE)
# ---------------------------------------------------------
JOURNAL_COLUMNS = [
    "Fecha",
    "Jugador",
    "Equipo",
    "Mercado",
    "Selección",
    "Casa",
    "Cuota Tomada",
    "Cuota Cierre",
    "Prob. Modelo (%)",
    "EV Inicial (%)",
    "Stake (u)",
    "Estado",
]

if "bet_journal" not in st.session_state:
    st.session_state["bet_journal"] = pd.DataFrame(columns=JOURNAL_COLUMNS)


def append_pick_to_journal(
    date_str: str,
    player: str,
    team: str,
    market: str,
    selection: str,
    book: str,
    odds_taken: float,
    model_prob: float,
    ev_pct: float,
    stake_u: float = 1.0,
) -> None:
    new_row = pd.DataFrame(
        [
            {
                "Fecha": date_str,
                "Jugador": player,
                "Equipo": team,
                "Mercado": market,
                "Selección": selection,
                "Casa": book,
                "Cuota Tomada": round(float(odds_taken), 2),
                "Cuota Cierre": round(float(odds_taken), 2),
                "Prob. Modelo (%)": round(float(model_prob), 1),
                "EV Inicial (%)": round(float(ev_pct), 1),
                "Stake (u)": round(float(stake_u), 2),
                "Estado": "Pendiente",
            }
        ]
    )
    st.session_state["bet_journal"] = pd.concat(
        [new_row, st.session_state["bet_journal"]], ignore_index=True
    )


# ---------------------------------------------------------
# INTERFAZ DE USUARIO (SIDEBAR Y PANEL PRINCIPAL)
# ---------------------------------------------------------
st.markdown(
    """
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.8rem;">
        <div>
            <span style="font-size:0.75rem; font-weight:700; letter-spacing:0.12em; color:#60A5FA; text-transform:uppercase;">
                NBA QUANT ENGINE • v2.8 LIVE EDITION
            </span>
            <h1 style="margin:0; font-size:1.75rem; font-weight:800; letter-spacing:-0.02em; color:#F9FAFB;">
                🏀 NBA Analytics & TikTok Live Center
            </h1>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

today_nba_date = datetime.now(NBA_TZ).date()
injuries_global = fetch_nba_injuries()
def_profiles_global = fetch_team_defensive_profiles()

with st.sidebar:
    st.header("⚙️ Control Central")

    season_label = st.selectbox("Temporada NBA", list(SEASON_OPTIONS.keys()), index=0)
    selected_season = SEASON_OPTIONS[season_label]

    search_mode = st.radio(
        "Modo de búsqueda",
        ["Partidos por Fecha (Cartelera)", "Todos los Equipos (30)"],
        index=0,
    )

    try:
        teams_list = fetch_nba_teams()
    except Exception as exc:
        st.error(f"Error al cargar equipos de ESPN: {exc}")
        st.stop()

    selected_team_id = None
    selected_team_obj = None
    active_game_context = None
    selected_context_date = today_nba_date

    if search_mode == "Partidos por Fecha (Cartelera)":
        col_d1, col_d2 = st.columns([3, 1])
        with col_d1:
            sidebar_date = st.date_input("Fecha de partidos", value=today_nba_date, key="sidebar_date")
            selected_context_date = sidebar_date
        with col_d2:
            st.write("")
            if st.button("🔄", key="refresh_sb_games", help="Actualizar partidos, calendario y lesiones desde ESPN"):
                fetch_scoreboard_by_date.clear()
                fetch_team_next_game.clear()
                fetch_nba_injuries.clear()

        target_yyyymmdd = sidebar_date.strftime("%Y%m%d")
        slate_games = fetch_scoreboard_by_date(target_yyyymmdd)

        if slate_games:
            game_labels = [g["label"] for g in slate_games]
            chosen_game_label = st.selectbox("Partido", game_labels)
            game_obj = next(g for g in slate_games if g["label"] == chosen_game_label)
            active_game_context = game_obj

            team_choice = st.radio(
                "Equipo del partido",
                [
                    (game_obj["away_id"], f"{game_obj['away_name']} (Visitante)"),
                    (game_obj["home_id"], f"{game_obj['home_name']} (Local)"),
                ],
                format_func=lambda x: x[1],
            )
            selected_team_id = team_choice[0]
            selected_team_obj = next((t for t in teams_list if t["id"] == selected_team_id), None)

            if not selected_team_obj:
                is_home = selected_team_id == game_obj["home_id"]
                selected_team_obj = {
                    "id": selected_team_id,
                    "name": game_obj["home_name"] if is_home else game_obj["away_name"],
                    "nickname": game_obj["home_abbr"] if is_home else game_obj["away_abbr"],
                    "abbr": game_obj["home_abbr"] if is_home else game_obj["away_abbr"],
                    "logo": game_obj["home_logo"] if is_home else game_obj["away_logo"],
                }
        else:
            st.warning(
                f"No hay partidos programados en ESPN para **{sidebar_date.strftime('%Y-%m-%d')}**. "
                "Elige otra fecha arriba o cambia a **Todos los Equipos (30)**."
            )
            st.stop()

    if search_mode == "Todos los Equipos (30)":
        team_names = [t["name"] for t in teams_list]
        default_idx = team_names.index("Los Angeles Lakers") if "Los Angeles Lakers" in team_names else 0
        chosen_team_name = st.selectbox("Franquicia NBA", team_names, index=default_idx)
        selected_team_obj = next(t for t in teams_list if t["name"] == chosen_team_name)
        selected_team_id = selected_team_obj["id"]

        auto_next = fetch_team_next_game(selected_team_id, selected_season)
        if auto_next:
            active_game_context = auto_next
            try:
                selected_context_date = datetime.strptime(auto_next["date_str"], "%Y-%m-%d").date()
            except ValueError:
                selected_context_date = today_nba_date

    roster = fetch_team_roster(selected_team_id)
    if not roster:
        st.warning("No se encontró plantilla activa para este equipo.")
        st.stop()

    player_labels = []
    for p in roster:
        inj = lookup_player_injury(injuries_global, p["id"], p["name"])
        inj_suffix = f" [{inj['status'].upper()}]" if inj else ""
        player_labels.append(f"{p['name']} (#{p['jersey']} - {p['position']}){inj_suffix}")

    chosen_player_label = st.selectbox("Jugador", player_labels)
    player_obj = roster[player_labels.index(chosen_player_label)]

    st.divider()
    st.subheader("🎯 Parámetros del Modelo")
    sample_window = st.slider("Ventana de partidos recientes (gráfico)", min_value=5, max_value=40, value=15)
    recent_weight = (
        st.slider(
            "Peso de los últimos 10 juegos en la proyección (%)",
            min_value=0,
            max_value=80,
            value=40,
            step=5,
        )
        / 100.0
    )
    location_filter = st.selectbox("Filtro de Localía (Muestra Histórica)", ["Todos", "Local", "Visitante"])

    st.divider()
    st.subheader("🔑 API de Cuotas (The Odds API)")
    secret_odds_key = st.secrets.get("ODDS_API_KEY", "") if hasattr(st, "secrets") else ""
    manual_odds_key = st.text_input(
        "ODDS_API_KEY (opcional si está en Secrets)",
        value=secret_odds_key,
        type="password",
        help="Obtén una clave gratuita en the-odds-api.com (500 peticiones/mes).",
    )
    active_odds_key = manual_odds_key.strip()


# ---------------------------------------------------------
# CARGA DE DATOS DEL JUGADOR Y PROYECCIÓN AUTOMÁTICA PRÓXIMO PARTIDO
# ---------------------------------------------------------
with st.spinner(f"Cargando perfil cuantitativo y contexto del próximo partido de {player_obj['name']}..."):
    df_games = ensure_derived_gamelog_columns(
        fetch_player_gamelog(player_obj["id"], selected_season, _schema_v=4)
    )

if df_games.empty:
    st.warning(
        f"No hay registros de partidos disponibles para **{player_obj['name']}** "
        f"en la temporada **{season_label}**. Prueba seleccionando una temporada anterior en el panel lateral."
    )
    st.stop()

if location_filter != "Todos":
    df_filtered = df_games[df_games["Localía"] == location_filter].reset_index(drop=True)
else:
    df_filtered = df_games.copy()

if df_filtered.empty:
    st.warning(f"No hay partidos registrados bajo el filtro '{location_filter}'.")
    st.stop()

df_filtered = ensure_derived_gamelog_columns(df_filtered)
player_injury = lookup_player_injury(injuries_global, player_obj["id"], player_obj["name"])

next_game_proj_ctx = compute_next_game_contextual_projection(
    df_full=df_games,
    player_id=player_obj["id"],
    team_id=selected_team_id,
    roster=roster,
    injuries_global=injuries_global,
    def_profiles_global=def_profiles_global,
    next_game_ctx=active_game_context,
    weight_recent=recent_weight,
    season=selected_season,
)

opponent_abbr = None
opponent_id = None
opponent_name = None
is_next_home = None

if active_game_context and selected_team_id:
    if selected_team_id == active_game_context["home_id"]:
        opponent_abbr = active_game_context["away_abbr"]
        opponent_id = active_game_context["away_id"]
        opponent_name = active_game_context["away_name"]
        is_next_home = True
    else:
        opponent_abbr = active_game_context["home_abbr"]
        opponent_id = active_game_context["home_id"]
        opponent_name = active_game_context["home_name"]
        is_next_home = False

# ---------------------------------------------------------
# CABECERA EJECUTIVA DEL PERFIL DEL JUGADOR Y PRÓXIMO PARTIDO
# ---------------------------------------------------------
st.markdown('<div class="player-hero-card">', unsafe_allow_html=True)
col_img, col_bio, col_ctx, col_team = st.columns([1.0, 4.1, 2.8, 1.0])

with col_img:
    if player_obj["headshot"]:
        st.image(player_obj["headshot"], width=105)
    else:
        st.markdown("### 🏀")

with col_bio:
    if player_injury:
        badge_cls = "badge-out" if player_injury["severity"] == "out" else "badge-gtd"
        badge_txt = f"{player_injury['tag']} — {player_injury['detail']}"
    else:
        badge_cls = "badge-healthy"
        badge_txt = "🟢 Activo / Disponible"

    uso_avg_val = float(df_filtered["Uso_36m"].mean()) if "Uso_36m" in df_filtered.columns else 0.0
    st.markdown(
        f"<div style='font-size:1.45rem; font-weight:800; color:#F9FAFB; margin-bottom:6px;'>"
        f"{player_obj['name']} <span style='color:#60A5FA; font-family:JetBrains Mono, monospace;'>#{player_obj['jersey']}</span> "
        f"<span class='{badge_cls}'>{badge_txt}</span></div>"
        f"<div style='margin-bottom:8px;'>"
        f"<span class='hero-pill'>{selected_team_obj.get('abbr', '')} • {selected_team_obj['name'] if selected_team_obj else ''}</span>"
        f"<span class='hero-pill'>Pos: {player_obj['position']}</span>"
        f"<span class='hero-pill'>{player_obj['height']} / {player_obj['weight']}</span>"
        f"<span class='hero-pill'>Uso 36m: {uso_avg_val:.1f}</span>"
        f"</div>"
        f"<span style='font-size:0.82rem; color:#9CA3AF;'>Muestra histórica ({location_filter}): {len(df_filtered)} PJ en {season_label}</span>",
        unsafe_allow_html=True,
    )

with col_ctx:
    if active_game_context:
        loc_str = "Local (vs)" if is_next_home else "Visitante (@)"
        g_date_lbl = active_game_context.get("date_str", "")
        ou_txt = f"{active_game_context['over_under']}" if active_game_context.get("over_under") else "N/D"
        sp_txt = active_game_context.get("odds_details") or (
            f"{active_game_context['spread']}" if active_game_context.get("spread") is not None else "N/D"
        )
        adj_m = next_game_proj_ctx["adj_means"]
        st.markdown(
            f"<div style='background:rgba(9,13,22,0.65); border:1px solid rgba(255,255,255,0.07); border-radius:12px; padding:10px 14px;'>"
            f"<div style='font-size:0.75rem; color:#9CA3AF; text-transform:uppercase; font-weight:700;'>Próximo Encuentro • {g_date_lbl}</div>"
            f"<div style='font-size:1.0rem; font-weight:700; color:#F3F4F6; margin:2px 0;'>{active_game_context['matchup']} <span style='font-size:0.8rem; color:#60A5FA;'>({loc_str} • {next_game_proj_ctx['rest_tag']})</span></div>"
            f"<div style='font-size:0.8rem; color:#D1D5DB; margin-bottom:6px;'>Vegas O/U: <b>{ou_txt}</b> | Línea: <b>{sp_txt}</b></div>"
            f"<div style='font-family:JetBrains Mono, monospace; font-size:0.82rem; color:#34D399; font-weight:700;'>"
            f"PROY: {adj_m['PTS']}P • {adj_m['REB']}R • {adj_m['AST']}A • {adj_m['PRA']} PRA</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    else:
        st.info("Sin próximo partido programado en calendario.")

with col_team:
    if selected_team_obj and selected_team_obj.get("logo"):
        st.image(selected_team_obj["logo"], width=78)

st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------
# NAVEGACIÓN MODULAR POR PESTAÑAS EJECUTIVAS
# ---------------------------------------------------------
(
    tab_tiktok_live,
    tab_match_preds,
    tab_expert_picks,
    tab_daily_pra,
    tab_3pm_finder,
    tab_profile_proj,
    tab_context_mc,
    tab_sgp_corr,
    tab_odds_ev,
    tab_journal,
    tab_gamelog,
) = st.tabs(
    [
        "🔴 TikTok Live (En Vivo)",
        "🎯 Predicción Partido",
        "🏆 Selecciones Élite (2 por Juego)",
        "🗓️ Radar PRA Jornada",
        "🎯 Buscador 3PM (Triples)",
        "📊 Proyecciones y Logros",
        "🧠 Contexto, Lesiones On/Off y Monte Carlo",
        "🔗 Correlaciones SGP",
        "💰 Cuotas EV+ (No-Vig) y Simulador",
        "📒 Bitácora ROI / CLV",
        "📋 Game Log Completo",
    ]
)

# =========================================================
# PESTAÑA 1: CENTRO INTERACTIVO TIKTOK LIVE (CHAT + MÓVIL)
# =========================================================
with tab_tiktok_live:
    st.markdown("### 🔴 Centro de Análisis Interactivo — TikTok Live")
    st.caption(
        "Analiza al instante cualquier jugador que pida tu audiencia en el Live. "
        "Compatible con lectura automática del chat (`!pick Jugador Línea Mercado`) o entrada rápida desde el teléfono."
    )

    tl_top1, tl_top2, tl_top3, tl_top4 = st.columns([1.3, 1.3, 1.3, 0.8])
    with tl_top1:
        auto_live_sync = st.toggle(
            "🔄 Escucha automática (cola)",
            value=False,
            key="tl_auto_sync",
            help="Actívalo cuando tengas el bot lector de chat corriendo en PC o Termux Android.",
        )
    with tl_top2:
        tiempo_pantalla_live = st.slider(
            "⏱️ Segundos por pedido en pantalla",
            min_value=8,
            max_value=30,
            value=14,
            step=2,
            key="tl_tiempo_pantalla",
        )
    with tl_top3:
        st.code("!pick Doncic 32.5 PTS", language="text")
    with tl_top4:
        if st.button("🗑️ Limpiar", key="clear_tl_queue", use_container_width=True):
            st.session_state["tiktok_live_queue"] = []
            st.session_state["tl_shown_id"] = None
            st.session_state["tl_shown_ts"] = 0.0
            try:
                with open(LIVE_QUEUE_FILE, "w", encoding="utf-8") as f:
                    json.dump([], f)
            except OSError:
                pass
            st.rerun()

    st.markdown("#### 📱 Consulta Rápida en Vivo (Toca y Analiza en 2 segundos)")
    q_c1, q_c2, q_c3, q_c4, q_c5 = st.columns([1.3, 2.0, 1.1, 1.1, 1.0])
    with q_c1:
        tl_user_in = st.text_input("Usuario Chat", value="@espectador", key="tl_quick_user")
    with q_c2:
        tl_player_in = st.text_input(
            "Nombre o Apellido NBA",
            value="Stephen Curry",
            placeholder="Ej: Jokic, Tatum, LeBron, Wemby...",
            key="tl_quick_player",
        )
    with q_c3:
        tl_market_in = st.selectbox(
            "Mercado",
            ["PTS", "REB", "AST", "3PM", "PRA", "PR", "PA", "RA", "STOCKS"],
            index=0,
            key="tl_quick_mkt",
        )
    with q_c4:
        tl_line_in = st.number_input(
            "Línea",
            min_value=0.5,
            max_value=80.0,
            value=24.5,
            step=0.5,
            key="tl_quick_line",
        )
    with q_c5:
        st.write("")
        if st.button("⚡ ANALIZAR", type="primary", use_container_width=True, key="tl_quick_btn"):
            push_tiktok_live_item({
                "id": str(int(datetime.now().timestamp() * 1000)),
                "user": tl_user_in.lstrip("@") or "espectador",
                "raw_comment": f"!pick {tl_player_in} {tl_line_in} {tl_market_in}",
                "player_query": tl_player_in.strip(),
                "line": float(tl_line_in),
                "market": tl_market_in,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
            })
            st.session_state["tl_shown_ts"] = 0.0

    chat_queue = load_tiktok_live_queue()

    if not chat_queue:
        st.info(
            "👆 Escribe el apellido de cualquier jugador arriba y presiona **⚡ ANALIZAR**, "
            "o activa la **Escucha automática del chat** mientras transmites tu TikTok Live."
        )
    else:
        with st.spinner("Consultando base de datos NBA en vivo..."):
            global_dir = build_global_player_directory()

        if "tl_shown_id" not in st.session_state:
            st.session_state["tl_shown_id"] = chat_queue[0]["id"]
            st.session_state["tl_shown_ts"] = time.time()

        ahora_tl = time.time()
        transcurrido_tl = ahora_tl - float(st.session_state.get("tl_shown_ts", 0.0))

        if auto_live_sync:
            if transcurrido_tl >= tiempo_pantalla_live:
                st.session_state["tl_shown_id"] = chat_queue[0]["id"]
                st.session_state["tl_shown_ts"] = ahora_tl
                transcurrido_tl = 0.0
            restante_tl = max(0, int(tiempo_pantalla_live - transcurrido_tl))
            prog_tl = min(1.0, transcurrido_tl / max(1, tiempo_pantalla_live))
            t_col1, t_col2 = st.columns([3, 1])
            with t_col1:
                st.caption(f"⏱️ Visible en pantalla por **{restante_tl}s** más antes de pasar al último pedido.")
                st.progress(prog_tl)
            with t_col2:
                if st.button("⏭️ Siguiente ya", key="tl_skip_btn", use_container_width=True):
                    st.session_state["tl_shown_id"] = chat_queue[0]["id"]
                    st.session_state["tl_shown_ts"] = 0.0
                    st.rerun()

        queue_labels = [
            f"[{item['timestamp']}] @{item['user']} → {item['player_query']} ({item['line'] or 'Auto'} {item['market']})"
            for item in chat_queue
        ]
        default_q_idx = 0
        if auto_live_sync and st.session_state.get("tl_shown_id"):
            for i, it in enumerate(chat_queue):
                if it["id"] == st.session_state["tl_shown_id"]:
                    default_q_idx = i
                    break

        selected_q_idx = st.selectbox(
            f"Cola de pedidos en vivo ({len(chat_queue)} recientes):",
            range(len(queue_labels)),
            index=default_q_idx,
            format_func=lambda i: queue_labels[i],
            key="tl_queue_selector",
        )
        active_req = chat_queue[selected_q_idx]
        found_p = resolve_player_from_query(active_req["player_query"], global_dir)

        if not found_p:
            st.warning(f"No se encontró ningún jugador NBA activo que coincida con **'{active_req['player_query']}'**.")
        else:
            if _normalize_text(active_req["player_query"]) != found_p["norm_name"]:
                st.caption(
                    f"✨ Coincidencia inteligente: `{active_req['player_query']}` → **{found_p['name']} ({found_p['team_abbr']})**"
                )

            df_live_p = ensure_derived_gamelog_columns(
                fetch_player_gamelog(found_p["id"], selected_season, _schema_v=4)
            )
            if df_live_p.empty:
                st.warning(f"Sin datos históricos para **{found_p['name']}** en {season_label}.")
            else:
                mkt_code = active_req["market"] if active_req["market"] in df_live_p.columns else "PTS"
                eval_line = (
                    float(active_req["line"])
                    if active_req["line"] is not None
                    else max(0.5, round(float(df_live_p[mkt_code].mean()) * 2) / 2 - 0.5)
                )

                p_next_g = fetch_team_next_game(found_p["team_id"], selected_season)
                p_roster = fetch_team_roster(found_p["team_id"])
                p_ctx = compute_next_game_contextual_projection(
                    df_full=df_live_p,
                    player_id=found_p["id"],
                    team_id=found_p["team_id"],
                    roster=p_roster,
                    injuries_global=injuries_global,
                    def_profiles_global=def_profiles_global,
                    next_game_ctx=p_next_g,
                    weight_recent=recent_weight,
                    season=selected_season,
                )
                ctx_mult = p_ctx["multipliers"].get(mkt_code, 1.0) if p_ctx["has_context"] else 1.0
                sim_live = calculate_prop_probabilities(
                    df_live_p, mkt_code, eval_line, weight_recent=recent_weight, context_multiplier=ctx_mult
                )
                p_inj = lookup_player_injury(injuries_global, found_p["id"], found_p["name"])

                prob_o = sim_live["prob_over"]
                cat_es_live = METRIC_SPANISH_NAMES.get(mkt_code, mkt_code)

                if p_inj and p_inj["severity"] == "out":
                    verdict_bg, verdict_txt = "#7F1D1D", f"🚑 JUGADOR DESCARTADO (OUT) — {p_inj['detail']}"
                elif prob_o >= 64.0 and sim_live["hit_rate_l10"] >= 60.0:
                    verdict_bg, verdict_txt = "#065F46", f"✅ OVER {eval_line} {mkt_code} ({cat_es_live}) — {prob_o}%"
                elif (100.0 - prob_o) >= 64.0 and sim_live["hit_rate_l10"] <= 40.0:
                    verdict_bg, verdict_txt = "#1E3A8A", f"✅ UNDER {eval_line} {mkt_code} ({cat_es_live}) — {100.0 - prob_o:.1f}%"
                else:
                    verdict_bg, verdict_txt = "#78350F", f"⚠️ LÍNEA AJUSTADA — Over {prob_o}% / Under {100.0 - prob_o:.1f}%"

                next_match_str = f"Próx: {p_next_g['matchup']} ({p_next_g['date_str']})" if p_next_g else "Sin juego hoy"

                st.markdown(
                    f"""
                    <div style="background:{verdict_bg}; border-radius:18px; padding:20px 24px; margin:12px 0; border:1px solid rgba(255,255,255,0.22); box-shadow:0 12px 28px rgba(0,0,0,0.4);">
                        <div style="font-size:0.88rem; color:#E5E7EB; font-weight:700; letter-spacing:0.03em;">
                            💬 PEDIDO POR: <span style="color:#FDE047;">@{active_req['user']}</span> &nbsp;•&nbsp; {next_match_str}
                        </div>
                        <div style="font-size:1.75rem; font-weight:800; color:#FFFFFF; margin:8px 0; line-height:1.2;">
                            {found_p['name']} ({found_p['team_abbr']})<br>{verdict_txt}
                        </div>
                        <div style="font-family:'JetBrains Mono', monospace; font-size:0.96rem; color:#F9FAFB; margin-top:8px;">
                            PROY. AJUSTADA: <b>{sim_live['projected_mean']} {mkt_code}</b> &nbsp;|&nbsp;
                            HR L10: <b>{sim_live['hit_rate_l10']}%</b> &nbsp;|&nbsp;
                            HR TEMP: <b>{sim_live['hit_rate_all']}%</b> &nbsp;|&nbsp;
                            CUOTA JUSTA: <b>{sim_live['fair_odds_over']}</b>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                lk1, lk2, lk3, lk4 = st.columns(4)
                lk1.metric(f"Prom. Temporada ({mkt_code})", f"{sim_live['mean_all']}")
                lk2.metric(f"Prom. Últimos 10", f"{sim_live['mean_l10']}")
                lk3.metric(f"Prom. Últimos 5", f"{sim_live['mean_l5']}")
                lk4.metric("Hit Rate Últ. 5", f"{sim_live['hit_rate_l5']}%")

                last10_df = df_live_p.head(10).iloc[::-1].copy()
                last10_df["Juego"] = last10_df["Fecha"].str[5:] + " " + last10_df["Rival"]
                fig_tl = go.Figure(
                    go.Bar(
                        x=last10_df["Juego"],
                        y=last10_df[mkt_code],
                        marker_color=["#10B981" if v > eval_line else "#EF4444" for v in last10_df[mkt_code]],
                        text=last10_df[mkt_code],
                        textposition="outside",
                    )
                )
                fig_tl.add_hline(
                    y=eval_line,
                    line_dash="dash",
                    line_color="#FBBF24",
                    line_width=2.5,
                    annotation_text=f"Línea: {eval_line}",
                )
                fig_tl.update_layout(
                    title=f"Últimos 10 partidos de {found_p['name']} — {mkt_code} vs Línea {eval_line}",
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(17,24,39,0.5)",
                    height=330,
                    margin=dict(l=15, r=15, t=45, b=20),
                )
                st.plotly_chart(fig_tl, use_container_width=True)

    if auto_live_sync:
        time.sleep(3)
        st.rerun()

# =========================================================
# PESTAÑA 2: PREDICCIÓN DE PARTIDOS DE LA JORNADA
# =========================================================
with tab_match_preds:
    st.markdown("### 🎯 Predicción de Partidos — Cartelera NBA")
    st.caption(
        "Proyección del ganador probable, marcador estimado y total esperado (O/U) para cada partido de la jornada, "
        "combinando récord actual, ventaja de localía, eficiencia defensiva/pace (ESPN) y líneas Vegas."
    )

    mp_c1, mp_c2 = st.columns([1.4, 0.6])
    with mp_c1:
        mp_date = st.date_input(
            "Fecha de la cartelera",
            value=selected_context_date,
            key="mp_date_picker",
        )
    with mp_c2:
        st.write("")
        if st.button("🔄 Actualizar", key="refresh_mp_board", use_container_width=True):
            fetch_scoreboard_by_date.clear()
            fetch_team_defensive_profiles.clear()

    mp_date_str = mp_date.strftime("%Y%m%d")
    mp_games = fetch_scoreboard_by_date(mp_date_str)

    if not mp_games:
        st.info(f"📅 No hay partidos programados en ESPN para el **{mp_date.strftime('%Y-%m-%d')}**.")
    else:
        summary_rows = []

        for g in mp_games:
            home_abbr = g.get("home_abbr", "LOC")
            away_abbr = g.get("away_abbr", "VIS")
            home_prof = def_profiles_global.get(home_abbr, {})
            away_prof = def_profiles_global.get(away_abbr, {})

            h_w, h_l = home_prof.get("wins", 0), home_prof.get("losses", 0)
            a_w, a_l = away_prof.get("wins", 0), away_prof.get("losses", 0)

            wp_home = h_w / max(1, h_w + h_l) if (h_w + h_l) > 0 else 0.5
            wp_away = a_w / max(1, a_w + a_l) if (a_w + a_l) > 0 else 0.5

            prob_home = max(18.0, min(85.0, 56.0 + (wp_home - wp_away) * 72.0))
            prob_away = round(100.0 - prob_home, 1)
            prob_home = round(prob_home, 1)

            total_est = float(g["over_under"]) if g.get("over_under") else round(
                (home_prof.get("pace_index", 226.0) + away_prof.get("pace_index", 226.0)) / 2.0, 1
            )
            spread_pts = round((prob_home - 50.0) * 0.28, 1)
            pts_home = round((total_est + spread_pts) / 2.0)
            pts_away = round((total_est - spread_pts) / 2.0)
            ganador = home_abbr if prob_home >= prob_away else away_abbr
            conf_ganador = prob_home if prob_home >= prob_away else prob_away
            spread_vegas = g.get("odds_details") or "N/D"

            if abs(prob_home - prob_away) >= 18:
                lectura = f"{ganador} parte con clara ventaja estadística para controlar el partido."
            elif abs(prob_home - prob_away) >= 8:
                lectura = f"Duelo competitivo con ligera ventaja para {ganador} en el cierre."
            else:
                lectura = "Partido muy parejo (50/50); se espera definición cerrada en el 4° cuarto."

            summary_rows.append({
                "Partido": g["matchup"],
                "Estado / Hora": g["status_detail"],
                "Favorito": ganador,
                "Prob. Favorito (%)": conf_ganador,
                f"Win% {away_abbr} / {home_abbr}": f"{prob_away:.1f}% / {prob_home:.1f}%",
                "Marcador Proy.": f"{pts_away} - {pts_home}",
                "Total O/U": total_est,
                "Línea Vegas": spread_vegas,
                "Def (VIS vs LOC)": f"#{away_prof.get('def_rank', '?')} vs #{home_prof.get('def_rank', '?')}",
            })

            with st.container(border=True):
                st.markdown(
                    f"**{g['matchup']}** &nbsp; `({g['status_detail']})` &nbsp;—&nbsp; "
                    f"Favorito proyectado: **`{ganador}` ({conf_ganador:.1f}%)**"
                )
                c1, c2, c3, c4 = st.columns(4)
                c1.metric(f"{away_abbr} ({a_w}-{a_l})", f"{prob_away:.1f}%")
                c2.metric(f"{home_abbr} ({h_w}-{h_l})", f"{prob_home:.1f}%")
                c3.metric("Marcador Proy.", f"{pts_away} - {pts_home}")
                c4.metric("Total Esperado (O/U)", f"{total_est}")
                st.progress(min(1.0, max(0.0, prob_home / 100.0)))
                st.caption(
                    f"📊 **Línea Vegas:** {spread_vegas} | "
                    f"🛡️ **Def {away_abbr}:** #{away_prof.get('def_rank', '?')} vs **Def {home_abbr}:** #{home_prof.get('def_rank', '?')} | "
                    f"⚡ **Pace:** #{away_prof.get('pace_rank', '?')} vs #{home_prof.get('pace_rank', '?')} | "
                    f"💡 {lectura}"
                )

        st.divider()
        st.markdown("#### 📋 Resumen Ejecutivo de Predicciones de la Jornada")
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

# =========================================================
# PESTAÑA 3: ANALIZADOR EXPERTO — 2 JUGADORES POR JUEGO (1 POR EQUIPO)
# =========================================================
with tab_expert_picks:
    st.markdown("### 🏆 Analizador Experto: Top 2 Jugadores por Juego (1 por Equipo)")
    st.caption(
        "Audita todos los históricos (Temporada, L10, L5, Hit Rates), Localía, Defensa/Pace del rival, "
        "Fatiga B2B, Líneas Vegas y Parte Médico para extraer **exactamente 1 jugador por equipo** "
        "indicando su mejor mercado específico (**Puntos, Rebotes, Asistencias, Triples o Combinadas**)."
    )

    exp_c1, exp_c2, exp_c3, exp_c4 = st.columns([1.2, 1.5, 1.3, 0.7])
    with exp_c1:
        exp_date = st.date_input(
            "Fecha de la jornada",
            value=selected_context_date,
            key="expert_date_picker",
        )
    with exp_c2:
        exp_market_scope = st.selectbox(
            "Mercados a evaluar",
            [
                "Todos los Mercados (PTS, REB, AST, 3PM, Combinadas)",
                "Solo Mercados Individuales (PTS, REB, AST, 3PM, STOCKS)",
                "Solo Puntos, Rebotes y Asistencias (PTS, REB, AST)",
            ],
            index=0,
            key="exp_market_scope",
        )
    with exp_c3:
        exp_min_mins = st.slider(
            "Minutos mínimos (L10)",
            min_value=16,
            max_value=34,
            value=22,
            key="expert_min_mins",
        )
    with exp_c4:
        st.write("")
        if st.button("🔄", key="refresh_expert_board", help="Recalcular selecciones con datos frescos"):
            build_expert_2_per_game_picks.clear()
            fetch_scoreboard_by_date.clear()
            fetch_nba_injuries.clear()

    if exp_market_scope == "Solo Mercados Individuales (PTS, REB, AST, 3PM, STOCKS)":
        allowed_tuple = ("PTS", "REB", "AST", "3PM", "STOCKS")
    elif exp_market_scope == "Solo Puntos, Rebotes y Asistencias (PTS, REB, AST)":
        allowed_tuple = ("PTS", "REB", "AST")
    else:
        allowed_tuple = ("PTS", "REB", "AST", "3PM", "PRA", "PR", "PA", "RA", "STOCKS")

    exp_date_str = exp_date.strftime("%Y%m%d")
    with st.spinner(f"Auditando históricos multi-mercado de toda la cartelera del {exp_date.strftime('%Y-%m-%d')}..."):
        df_expert = build_expert_2_per_game_picks(
            exp_date_str,
            selected_season,
            weight_recent=recent_weight,
            min_minutes=float(exp_min_mins),
            allowed_metrics=allowed_tuple,
        )

    if df_expert.empty:
        st.info(
            f"No hay partidos programados o suficientes datos históricos para el **{exp_date.strftime('%Y-%m-%d')}**."
        )
    else:
        total_games_cov = df_expert["Partido"].nunique()
        avg_prob_exp = round(float(df_expert["Prob. Modelo (%)"].mean()), 1)
        avg_hr10_exp = round(float(df_expert["Hit Rate L10 (%)"].mean()), 1)
        top_global = df_expert.sort_values("Índice Confianza", ascending=False).iloc[0]

        ek1, ek2, ek3, ek4 = st.columns(4)
        ek1.metric("Juegos Auditados", f"{total_games_cov}")
        ek2.metric("Selecciones (1 por Equipo)", f"{len(df_expert)}")
        ek3.metric("Prob. Modelo / HR L10 Medio", f"{avg_prob_exp}% / {avg_hr10_exp}%")
        ek4.metric(
            "Pick #1 de la Jornada",
            f"{top_global['Jugador']} ({top_global['Equipo']})",
            f"{top_global['Pick Recomendado']} ({top_global['Prob. Modelo (%)']}%)",
        )

        st.divider()

        for matchup_name, grp in df_expert.groupby("Partido", sort=False):
            st.markdown(f"#### 🏟️ {matchup_name} &nbsp; `({grp.iloc[0]['Horario / Estado']})`")
            g_cols = st.columns(2)
            for idx, (_, row) in enumerate(grp.iterrows()):
                with g_cols[idx % 2]:
                    st.metric(
                        label=f"{row['Equipo']} • {row['Jugador']} ({row['Pos']}) • [{row['Categoría']}]",
                        value=f"{row['Pick Recomendado']}",
                        delta=f"Prob: {row['Prob. Modelo (%)']}% | HR L10: {row['Hit Rate L10 (%)']}% | Cuota Justa: {row['Cuota Justa']}",
                    )
                    st.caption(
                        f"**Proy. Ajustada:** `{row['Proy. Ajustada']}` (Temp/L10: `{row['Prom. Temp / L10']}`) • "
                        f"**HR Temp:** `{row['Hit Rate Temp (%)']}%` • {row['Factores Clave']}"
                    )

        st.divider()
        st.markdown("#### 📊 Tabla Consolidada de Selecciones (2 por Juego)")
        cols_export = [
            "Partido", "Equipo", "Jugador", "Salud", "Categoría", "Pick Recomendado",
            "Proy. Ajustada", "Prom. Temp / L10", "Prob. Modelo (%)",
            "Hit Rate L10 (%)", "Hit Rate Temp (%)", "Cuota Justa",
            "Índice Confianza", "Factores Clave"
        ]
        st.dataframe(
            df_expert[cols_export],
            use_container_width=True,
            hide_index=True,
            column_config={
                "Prob. Modelo (%)": st.column_config.ProgressColumn(
                    "Prob. Modelo (%)", min_value=0, max_value=100, format="%.1f%%"
                ),
                "Hit Rate L10 (%)": st.column_config.ProgressColumn(
                    "Hit Rate L10 (%)", min_value=0, max_value=100, format="%.1f%%"
                ),
            },
        )

        st.markdown("#### 💾 Enviar Selección Élite a la Bitácora ROI / CLV")
        b_c1, b_c2, b_c3 = st.columns([2.2, 1.1, 1.1])
        pick_options = [
            f"{r['Partido']} | {r['Jugador']} ({r['Equipo']}) — {r['Pick Recomendado']} (Cuota Justa: {r['Cuota Justa']})"
            for _, r in df_expert.iterrows()
        ]
        with b_c1:
            chosen_pick_str = st.selectbox("Seleccionar pick:", pick_options, key="exp_journal_sel")
        chosen_row = df_expert.iloc[pick_options.index(chosen_pick_str)]
        with b_c2:
            exp_book_odds = st.number_input(
                "Cuota ofrecida (Decimal):",
                min_value=1.01,
                max_value=20.0,
                value=float(max(1.20, chosen_row["Cuota Justa"])),
                step=0.05,
                key="exp_journal_odds",
            )
        with b_c3:
            st.write("")
            if st.button("💾 Guardar en Bitácora", key="save_expert_pick_btn", type="primary"):
                val_check = evaluate_bet_value(float(chosen_row["Prob. Modelo (%)"]), exp_book_odds)
                append_pick_to_journal(
                    date_str=exp_date.strftime("%Y-%m-%d"),
                    player=chosen_row["Jugador"],
                    team=chosen_row["Equipo"],
                    market=chosen_row["_metric"],
                    selection=f"Over {chosen_row['_line']}",
                    book="Analizador Élite",
                    odds_taken=exp_book_odds,
                    model_prob=float(chosen_row["Prob. Modelo (%)"]),
                    ev_pct=val_check["ev_pct"],
                    stake_u=max(0.25, val_check["kelly_quarter_pct"]),
                )
                st.toast(f"Pick de {chosen_row['Jugador']} guardado en Bitácora ROI / CLV.")

# =========================================================
# PESTAÑA 4: RADAR PRA DE LA JORNADA POR FECHA
# =========================================================
with tab_daily_pra:
    st.markdown("### 🗓️ Radar PRA de la Jornada: Jugadores y Partidos por Fecha")
    st.caption(
        "Consulta los partidos de cualquier fecha y el rendimiento **PRA (Puntos + Rebotes + Asistencias)** "
        "en vivo, finalizado y proyectado para ese partido (ajustado por rival, fatiga B2B y parte médico)."
    )

    pra_ctrl1, pra_ctrl2, pra_ctrl3, pra_ctrl4, pra_ctrl5 = st.columns([1.2, 2.0, 1.3, 1.3, 0.8])

    with pra_ctrl1:
        pra_board_date = st.date_input(
            "Seleccionar fecha",
            value=selected_context_date,
            key="pra_board_date_picker",
        )

    pra_date_str = pra_board_date.strftime("%Y%m%d")
    daily_games = fetch_scoreboard_by_date(pra_date_str)

    with pra_ctrl2:
        if daily_games:
            game_filter_options = ["Todos los partidos del día"] + [g["label"] for g in daily_games]
            chosen_pra_game = st.selectbox(
                f"Partidos del {pra_board_date.strftime('%d/%m/%Y')} ({len(daily_games)})",
                game_filter_options,
                key="pra_board_game_filter",
            )
        else:
            chosen_pra_game = "Todos los partidos del día"
            st.selectbox(
                f"Partidos del {pra_board_date.strftime('%d/%m/%Y')} (0)",
                ["Sin partidos programados"],
                disabled=True,
            )

    with pra_ctrl3:
        only_active_rotation = st.checkbox(
            "Solo jugadores con PJ > 0",
            value=True,
            help="Oculta jugadores sin partidos jugados en la temporada seleccionada.",
        )

    with pra_ctrl4:
        hide_injured_out = st.checkbox(
            "Ocultar lesionados (OUT)",
            value=False,
            help="Filtra jugadores descartados oficialmente en el parte médico de ESPN.",
        )

    with pra_ctrl5:
        st.write("")
        if st.button("🔄", key="refresh_pra_board", help="Refrescar marcadores, lesiones y PRA"):
            fetch_scoreboard_by_date.clear()
            build_daily_pra_board.clear()
            fetch_nba_injuries.clear()

    if not daily_games:
        st.info(
            f"📅 No hay partidos de la NBA programados para el **{pra_board_date.strftime('%Y-%m-%d')}**. "
            "Selecciona otra fecha en el calendario de arriba para explorar la cartelera."
        )
    else:
        if chosen_pra_game == "Todos los partidos del día":
            selected_event_ids = tuple(g["event_id"] for g in daily_games)
        else:
            matched_g = next((g for g in daily_games if g["label"] == chosen_pra_game), None)
            selected_event_ids = (matched_g["event_id"],) if matched_g else tuple()

        with st.spinner(f"Construyendo tablero PRA del {pra_board_date.strftime('%Y-%m-%d')}..."):
            df_pra_board = build_daily_pra_board(
                pra_date_str,
                selected_event_ids,
                selected_season,
                weight_recent=recent_weight,
            )

        if df_pra_board.empty:
            st.warning("No se encontraron registros de jugadores para los partidos seleccionados.")
        else:
            df_pra_view = df_pra_board.copy()
            if only_active_rotation:
                df_pra_view = df_pra_view[
                    (df_pra_view["PJ"] > 0) | (df_pra_view["PRA Partido (Vivo/Final)"].notna())
                ].reset_index(drop=True)
            if hide_injured_out:
                df_pra_view = df_pra_view[~df_pra_view["_is_out"]].reset_index(drop=True)

            display_pra_cols = [c for c in df_pra_view.columns if c != "_is_out"]

            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            m_col1.metric("Partidos en Cartelera", f"{len(daily_games)}")
            m_col2.metric("Jugadores Listados", f"{len(df_pra_view)}")

            if not df_pra_view.empty:
                top_proj_row = df_pra_view.sort_values("PRA Próx. Partido", ascending=False).iloc[0]
                m_col3.metric(
                    "Mayor PRA Próx. Partido",
                    f"{top_proj_row['PRA Próx. Partido']} PRA",
                    f"{top_proj_row['Jugador']} ({top_proj_row['Equipo']})",
                )

                live_subset = df_pra_view[df_pra_view["PRA Partido (Vivo/Final)"].notna()]
                if not live_subset.empty:
                    top_live_row = live_subset.sort_values("PRA Partido (Vivo/Final)", ascending=False).iloc[0]
                    m_col4.metric(
                        "Líder PRA en Vivo / Final",
                        f"{top_live_row['PRA Partido (Vivo/Final)']} PRA",
                        f"{top_live_row['Jugador']} ({top_live_row['Equipo']})",
                    )
                else:
                    m_col4.metric("Estado de Jornada", "Pre-partido", "Sin juegos iniciados aún")

            st.dataframe(
                df_pra_view[display_pra_cols],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "PRA Partido (Vivo/Final)": st.column_config.NumberColumn(
                        "PRA Partido (Vivo/Final)",
                        format="%.1f",
                    ),
                    "PRA Próx. Partido": st.column_config.NumberColumn("PRA Próx. Partido", format="%.1f"),
                    "PRA Temp.": st.column_config.NumberColumn("PRA Temp.", format="%.1f"),
                    "PRA L10": st.column_config.NumberColumn("PRA L10", format="%.1f"),
                    "PRA L5": st.column_config.NumberColumn("PRA L5", format="%.1f"),
                },
            )

            pra_csv = df_pra_view[display_pra_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"⬇️ Descargar Tabla PRA del {pra_board_date.strftime('%Y-%m-%d')} (CSV)",
                data=pra_csv,
                file_name=f"NBA_PRA_Jornada_{pra_date_str}.csv",
                mime="text/csv",
                key="download_pra_board_csv",
            )

# =========================================================
# PESTAÑA 5: BUSCADOR DE TRIPLES (3PM) — MODELO POISSON
# =========================================================
with tab_3pm_finder:
    st.markdown("### 🎯 Buscador de Jugadores Más Probables de Triples (3PM)")
    st.caption(
        "Escáner diario de triples por jugador mediante **Distribución de Poisson** ajustada por "
        "defensa/ritmo del rival, descanso B2B y parte médico oficial."
    )

    t3_c1, t3_c2, t3_c3, t3_c4, t3_c5 = st.columns([1.2, 1.8, 1.5, 1.2, 0.7])
    with t3_c1:
        t3_date = st.date_input(
            "Fecha de jornada",
            value=selected_context_date,
            key="t3_date_picker",
        )
    t3_date_str = t3_date.strftime("%Y%m%d")
    t3_games = fetch_scoreboard_by_date(t3_date_str)

    with t3_c2:
        if t3_games:
            t3_game_opts = ["Todos los partidos del día"] + [g["label"] for g in t3_games]
            t3_game_sel = st.selectbox("Filtrar partido", t3_game_opts, key="t3_game_sel")
        else:
            t3_game_sel = "Todos los partidos del día"
            st.selectbox("Filtrar partido", ["Sin partidos programados"], disabled=True, key="t3_no_games")

    with t3_c3:
        t3_line_sel = st.selectbox(
            "Línea de Triples (3PM)",
            [
                "1+ Triple (Over 0.5)",
                "2+ Triples (Over 1.5)",
                "3+ Triples (Over 2.5)",
                "4+ Triples (Over 3.5)",
            ],
            index=1,
            key="t3_line_sel",
        )

    with t3_c4:
        t3_hide_out = st.checkbox("Ocultar lesionados (OUT)", value=True, key="t3_hide_out")

    with t3_c5:
        st.write("")
        if st.button("🔄", key="refresh_3pm_board", help="Refrescar datos de triples"):
            build_daily_3pm_board.clear()
            fetch_scoreboard_by_date.clear()

    f3_c1, f3_c2 = st.columns(2)
    with f3_c1:
        t3_min_mins = st.slider("Minutos mínimos promedio (L10)", 10, 38, 22, key="t3_min_mins")
    with f3_c2:
        t3_min_3pa = st.slider("Intentos de triple mínimos (3PA L10)", 1.0, 12.0, 4.0, step=0.5, key="t3_min_3pa")

    if not t3_games:
        st.info(f"📅 No hay partidos NBA programados para el **{t3_date.strftime('%Y-%m-%d')}**.")
    else:
        if t3_game_sel == "Todos los partidos del día":
            t3_event_ids = tuple(g["event_id"] for g in t3_games)
        else:
            matched_t3_g = next((g for g in t3_games if g["label"] == t3_game_sel), None)
            t3_event_ids = (matched_t3_g["event_id"],) if matched_t3_g else tuple()

        with st.spinner(f"Calculando probabilidades Poisson de triples para el {t3_date.strftime('%Y-%m-%d')}..."):
            df_3pm_raw = build_daily_3pm_board(
                t3_date_str,
                t3_event_ids,
                selected_season,
                weight_recent=recent_weight,
            )

        if df_3pm_raw.empty:
            st.warning("No se encontraron estadísticas suficientes para esta jornada.")
        else:
            df_3pm = df_3pm_raw.copy()
            if t3_hide_out:
                df_3pm = df_3pm[~df_3pm["_is_out"]].copy()

            df_3pm = df_3pm[
                (df_3pm["MIN (L10)"] >= t3_min_mins) & (df_3pm["3PA (L10)"] >= t3_min_3pa)
            ].copy()

            mapa_t3 = {
                "1+ Triple (Over 0.5)": ("Prob 1+ (%)", "HR L10 (1+)", "Over 0.5"),
                "2+ Triples (Over 1.5)": ("Prob 2+ (%)", "HR L10 (2+)", "Over 1.5"),
                "3+ Triples (Over 2.5)": ("Prob 3+ (%)", "HR L10 (3+)", "Over 2.5"),
                "4+ Triples (Over 3.5)": ("Prob 4+ (%)", "HR L10 (4+)", "Over 3.5"),
            }
            col_prob_3, col_hr_3, sel_short = mapa_t3[t3_line_sel]

            df_3pm["Cuota Justa"] = np.where(
                df_3pm[col_prob_3] > 0, np.round(100.0 / df_3pm[col_prob_3], 2), 99.0
            )
            df_3pm["Score Confianza"] = np.round(
                (0.60 * df_3pm[col_prob_3]) + (0.40 * df_3pm[col_hr_3]), 1
            )
            df_3pm = df_3pm.sort_values(
                by=["Score Confianza", "λ Proy. 3PM"], ascending=False
            ).reset_index(drop=True)

            if df_3pm.empty:
                st.warning("Ningún jugador cumple los filtros actuales de minutos e intentos de triple.")
            else:
                st.markdown(f"#### 🏆 Top Candidatos — {t3_line_sel}")
                top3_t = df_3pm.head(3)
                top_cols = st.columns(min(3, len(top3_t)))
                for idx, (_, row) in enumerate(top3_t.iterrows()):
                    with top_cols[idx]:
                        st.metric(
                            label=f"#{idx+1} {row['Jugador']} ({row['Equipo']} {row['Rival']})",
                            value=f"{row[col_prob_3]}% Poisson",
                            delta=f"HR L10: {int(row[col_hr_3])}% | Cuota Justa: {row['Cuota Justa']}",
                        )
                        st.caption(
                            f"λ Proy: {row['λ Proy. 3PM']} | 3PA L10: {row['3PA (L10)']} | Racha L5: [{row['Racha L5 (3PM)']}]"
                        )

                cols_vista_3pm = [
                    "Jugador", "Salud", "Equipo", "Rival", "3PM Vivo/Final",
                    "MIN (L10)", "3PA (L10)", "3P% Temp", "Prom L5", "Prom L10",
                    "λ Proy. 3PM", "Racha L5 (3PM)", col_prob_3, col_hr_3,
                    "Cuota Justa", "Score Confianza"
                ]
                st.dataframe(
                    df_3pm[cols_vista_3pm],
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        col_prob_3: st.column_config.ProgressColumn(
                            col_prob_3, min_value=0, max_value=100, format="%.1f%%"
                        ),
                        col_hr_3: st.column_config.ProgressColumn(
                            col_hr_3, min_value=0, max_value=100, format="%.0f%%"
                        ),
                    },
                )

                st.divider()
                st.markdown("#### 💰 Verificador Rápido +EV y Registro en Bitácora")
                ev3_c1, ev3_c2, ev3_c3, ev3_c4 = st.columns([1.8, 1.2, 1.3, 1.2])
                with ev3_c1:
                    jug_3_sel = st.selectbox("Jugador:", df_3pm["Jugador"].tolist(), key="ev3_jug_sel")
                fila_3 = df_3pm[df_3pm["Jugador"] == jug_3_sel].iloc[0]

                with ev3_c2:
                    cuota_3_casa = st.number_input(
                        "Cuota Casa (Decimal):", min_value=1.01, max_value=30.0, value=1.85, step=0.05, key="ev3_cuota"
                    )

                val_3 = evaluate_bet_value(float(fila_3[col_prob_3]), cuota_3_casa)
                with ev3_c3:
                    st.metric(
                        label=f"EV ({sel_short} 3PM)",
                        value=f"{val_3['ev_pct']:+.1f}%",
                        delta="APOSTAR (+EV)" if val_3["is_value"] else "SIN VALOR (-EV)",
                        delta_color="normal" if val_3["is_value"] else "inverse",
                    )

                with ev3_c4:
                    st.write("")
                    if st.button("💾 Guardar en Bitácora", key="save_3pm_pick"):
                        append_pick_to_journal(
                            date_str=t3_date.strftime("%Y-%m-%d"),
                            player=fila_3["Jugador"],
                            team=fila_3["Equipo"],
                            market="3PM",
                            selection=sel_short,
                            book="Buscador 3PM",
                            odds_taken=cuota_3_casa,
                            model_prob=float(fila_3[col_prob_3]),
                            ev_pct=val_3["ev_pct"],
                            stake_u=max(0.25, val_3["kelly_quarter_pct"]),
                        )
                        st.toast(f"Pick 3PM de {fila_3['Jugador']} guardado en Bitácora ROI / CLV.")

# =========================================================
# PESTAÑA 6: PROYECCIONES Y RADAR DE LOGROS (DD / TD)
# =========================================================
with tab_profile_proj:
    st.markdown("### 📊 Promedios Generales vs. Forma Reciente (Últimos 5 Juegos)")

    df_l5 = df_filtered.head(5)
    kpi_cols = st.columns(7)

    kpi_specs = [
        ("PTS", "Puntos"),
        ("REB", "Rebotes"),
        ("AST", "Asistencias"),
        ("PRA", "Pts+Reb+Ast"),
        ("3PM", "Triples"),
        ("STOCKS", "Rob+Tap"),
        ("MIN", "Minutos"),
    ]

    for idx, (col_key, label) in enumerate(kpi_specs):
        season_avg = df_filtered[col_key].mean()
        l5_avg = df_l5[col_key].mean()
        delta_val = l5_avg - season_avg
        kpi_cols[idx].metric(
            label=label,
            value=f"{season_avg:.1f}",
            delta=f"{delta_val:+.1f} (L5)",
        )

    eff_cols = st.columns(6)
    eff_cols[0].metric("FG% (Campo)", f"{df_filtered['FG%'].mean():.1f}%")
    eff_cols[1].metric("3P% (Triples)", f"{df_filtered['3P%'].mean():.1f}%")
    eff_cols[2].metric("FT% (Libres)", f"{df_filtered['FT%'].mean():.1f}%")
    eff_cols[3].metric("Índice Uso (36m)", f"{df_filtered['Uso_36m'].mean():.1f}")
    eff_cols[4].metric("Doble-Doble %", f"{df_filtered['DD'].mean() * 100:.1f}%")
    eff_cols[5].metric("Triple-Doble %", f"{df_filtered['TD'].mean() * 100:.1f}%")

    st.divider()
    st.markdown("### 🔮 Proyección Automática del Próximo Partido")

    active_mults = next_game_proj_ctx["multipliers"] if next_game_proj_ctx["has_context"] else None
    df_expectations = generate_player_expectations(
        df_filtered, weight_recent=recent_weight, multipliers_map=active_mults
    )
    df_milestones = calculate_milestones_analysis(
        df_filtered, weight_recent=recent_weight, multipliers_map=active_mults
    )

    exp_map = dict(zip(df_expectations["Categoría"], df_expectations["Proy. Próx. Partido"]))
    floor_map = dict(zip(df_expectations["Categoría"], df_expectations["Piso Seguro (75%)"]))

    top_picks = df_milestones[
        (df_milestones["Probabilidad (%)"] >= 65.0) & (df_milestones["Hit Rate L10 (%)"] >= 60.0)
    ].head(4)

    match_header = (
        f"({active_game_context['matchup']} — {active_game_context.get('date_str', '')})"
        if active_game_context
        else "(Sin partido próximo programado)"
    )

    summary_lines = [
        f"**Proyección Ajustada Próximo Partido {match_header} para {player_obj['name']}:** "
        f"**{exp_map['Puntos (PTS)']} PTS** (piso {floor_map['Puntos (PTS)']})  |  "
        f"**{exp_map['Rebotes (REB)']} REB** (piso {floor_map['Rebotes (REB)']})  |  "
        f"**{exp_map['Asistencias (AST)']} AST** (piso {floor_map['Asistencias (AST)']})  |  "
        f"**{exp_map['Triples Anotados (3PM)']} Triples**  |  "
        f"**{exp_map['Puntos + Rebotes + Asist. (PRA)']} PRA**"
    ]

    if not top_picks.empty:
        picks_str = "  •  ".join(
            [
                f"**{r['Logro / Hito']}** (Prob: {r['Probabilidad (%)']}% | L10: {r['Hit Rate L10 (%)']}%)"
                for _, r in top_picks.iterrows()
            ]
        )
        summary_lines.append(f"**Logros con mayor respaldo estadístico:** {picks_str}")

    st.success("\n\n".join(summary_lines))

    if next_game_proj_ctx.get("factor_notes"):
        with st.expander("🔍 Ver desglose de factores aplicados al próximo partido", expanded=True):
            for note in next_game_proj_ctx["factor_notes"]:
                st.markdown(f"- {note}")

    sub_t1, sub_t2 = st.tabs(
        ["📈 Proyecciones por Estadística (PTS, REB, AST, 3PM)", "🏆 Radar de Logros e Hitos (Dobles-Dobles y Escalones)"]
    )

    with sub_t1:
        st.caption(
            "Compara la **Proy. Base** (temporada + últimos 10) frente a la **Proy. Próx. Partido** "
            "(tras aplicar localía, defensa/ritmo del rival, descanso B2B, bajas OUT y líneas Vegas)."
        )
        st.dataframe(df_expectations, use_container_width=True, hide_index=True)

    with sub_t2:
        filter_cat = st.selectbox(
            "Filtrar logros por categoría",
            ["Todos los Logros", "Puntos", "Rebotes", "Asistencias", "Triples", "Combinadas y Defensa", "Especiales (DD / TD)"],
            index=0,
        )

        df_m_view = df_milestones.copy()
        if filter_cat != "Todos los Logros":
            df_m_view = df_m_view[df_m_view["Categoría"] == filter_cat]

        st.dataframe(
            df_m_view,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Probabilidad (%)": st.column_config.ProgressColumn(
                    "Probabilidad (%)", min_value=0, max_value=100, format="%.1f%%"
                ),
                "Hit Rate L10 (%)": st.column_config.ProgressColumn(
                    "Hit Rate L10 (%)", min_value=0, max_value=100, format="%.1f%%"
                ),
            },
        )

# =========================================================
# PESTAÑA 7: CONTEXTO DEL PARTIDO, LESIONES ON/OFF Y MONTE CARLO
# =========================================================
with tab_context_mc:
    st.markdown("### 🏟️ Contexto del Partido: Líneas Vegas, Ajuste por Rival y Fatiga (B2B)")

    ctx_c1, ctx_c2 = st.columns([1.4, 2.1])

    with ctx_c1:
        opp_options = [f"{t['abbr']} - {t['name']}" for t in teams_list if t["id"] != selected_team_id]
        default_opp_idx = 0
        if opponent_abbr:
            for i, opt in enumerate(opp_options):
                if opt.startswith(f"{opponent_abbr} -"):
                    default_opp_idx = i
                    break

        chosen_opp_label = st.selectbox("Rival a evaluar (Ajuste Defensivo y H2H)", opp_options, index=default_opp_idx)
        chosen_opp_abbr = chosen_opp_label.split(" - ")[0].strip()
        opp_profile = def_profiles_global.get(chosen_opp_abbr, {})

        last_game_dt = pd.to_datetime(df_games.iloc[0]["Fecha"], errors="coerce")
        target_dt = pd.to_datetime(selected_context_date)
        if pd.notna(last_game_dt):
            upcoming_rest_days = max(0, int((target_dt - last_game_dt).days) - 1)
        else:
            upcoming_rest_days = 1

        if upcoming_rest_days == 0:
            upcoming_rest_tag = "0d (Back-to-Back)"
        elif upcoming_rest_days == 1:
            upcoming_rest_tag = "1d (Normal)"
        else:
            upcoming_rest_tag = "2+d (Descansado)"

        st.markdown(f"**Condición de descanso estimada:** `{upcoming_rest_tag}`")

        if active_game_context and opponent_abbr == chosen_opp_abbr:
            ou_val = active_game_context.get("over_under")
            sp_val = active_game_context.get("spread")
            if ou_val and ou_val >= 232.0:
                st.success(f"⚡ **Alerta de Ritmo Alto:** Total Vegas de **{ou_val} pts** favorece posesiones extra y volumen ofensivo.")
            elif ou_val and ou_val <= 214.0:
                st.warning(f"🛡️ **Partido Cerrado / Ritmo Lento:** Total Vegas bajo (**{ou_val} pts**).")

            if sp_val is not None and abs(sp_val) >= 13.5:
                st.error(
                    f"🚨 **Alerta de Paliza (Blowout Risk):** Hándicap de **{sp_val:+.1f} pts**. "
                    "Riesgo elevado de que los titulares descansen en el 4° cuarto."
                )

    with ctx_c2:
        if opp_profile:
            def_rank = opp_profile.get("def_rank", 15)
            pace_rank = opp_profile.get("pace_rank", 15)
            ppg_allowed = opp_profile.get("ppg_against", 114.0)
            adj_factor = opp_profile.get("adj_factor", 1.0)

            base_pts_proj = float(df_expectations.loc[df_expectations["Categoría"] == "Puntos (PTS)", "Proy. Base"].iloc[0])
            base_pra_proj = float(df_expectations.loc[df_expectations["Categoría"] == "Puntos + Rebotes + Asist. (PRA)", "Proy. Base"].iloc[0])

            adj_pts = round(base_pts_proj * adj_factor, 1)
            adj_pra = round(base_pra_proj * adj_factor, 1)

            rc1, rc2, rc3, rc4 = st.columns(4)
            rc1.metric(f"Defensa {chosen_opp_abbr}", f"#{def_rank} NBA", f"{ppg_allowed} PTS/PJ perm.")
            rc2.metric(f"Ritmo (Pace) {chosen_opp_abbr}", f"#{pace_rank} NBA", f"Factor: {adj_factor:.2f}x")
            rc3.metric("PTS Ajustado Rival", f"{adj_pts}", f"{adj_pts - base_pts_proj:+.1f} vs base")
            rc4.metric("PRA Ajustado Rival", f"{adj_pra}", f"{adj_pra - base_pra_proj:+.1f} vs base")

        st.markdown("**Rendimiento Histórico según Días de Descanso (Fatiga B2B):**")
        rest_summary = (
            df_games.groupby("Descanso", as_index=False)
            .agg(
                PJ=("PTS", "count"),
                MIN=("MIN", "mean"),
                PTS=("PTS", "mean"),
                REB=("REB", "mean"),
                AST=("AST", "mean"),
                PRA=("PRA", "mean"),
            )
            .round(1)
        )
        st.dataframe(rest_summary, use_container_width=True, hide_index=True)

        df_h2h = df_games[df_games["Oponente"] == chosen_opp_abbr]
        if not df_h2h.empty:
            st.markdown(f"**Historial Directo (Head-to-Head) vs. {chosen_opp_abbr} ({len(df_h2h)} partidos):**")
            h2h_cols = ["Fecha", "Rival", "Resultado", "MIN", "PTS", "REB", "AST", "3PM", "PRA"]
            st.dataframe(df_h2h[h2h_cols], use_container_width=True, hide_index=True)
        else:
            st.caption(f"Sin enfrentamientos previos registrados contra {chosen_opp_abbr} en {season_label}.")

    st.divider()

    st.markdown("### 🚑 Parte Médico del Equipo y Simulador *Without Player X* (Usage Bump)")
    st.caption(
        "Selecciona un compañero de equipo para medir cómo cambian las estadísticas y la tasa de uso "
        f"de **{player_obj['name']}** en los partidos donde ese compañero no jugó."
    )

    inj_col1, inj_col2 = st.columns([1.3, 2.2])

    with inj_col1:
        team_injuries = []
        for mate in roster:
            minj = lookup_player_injury(injuries_global, mate["id"], mate["name"])
            if minj:
                team_injuries.append(
                    {
                        "Jugador": mate["name"],
                        "Pos": mate["position"],
                        "Estado": minj["tag"],
                        "Detalle": minj["detail"],
                    }
                )

        if team_injuries:
            st.markdown("**Reportados en Parte Médico del Equipo:**")
            st.dataframe(pd.DataFrame(team_injuries), use_container_width=True, hide_index=True)
        else:
            st.info("Sin jugadores reportados en el parte médico oficial del equipo.")

        teammates_list = [m for m in roster if m["id"] != player_obj["id"]]
        if teammates_list:
            teammates_sorted = sorted(
                teammates_list,
                key=lambda m: (0 if lookup_player_injury(injuries_global, m["id"], m["name"]) else 1, m["name"]),
            )
            tm_labels = [
                f"{m['name']} ({m['position']})"
                + (
                    f" — {lookup_player_injury(injuries_global, m['id'], m['name'])['tag']}"
                    if lookup_player_injury(injuries_global, m['id'], m['name'])
                    else ""
                )
                for m in teammates_sorted
            ]
            chosen_tm_label = st.selectbox("Simular ausencia de compañero:", tm_labels)
            chosen_tm = teammates_sorted[tm_labels.index(chosen_tm_label)]
        else:
            chosen_tm = None

    with inj_col2:
        if chosen_tm:
            df_tm_games = ensure_derived_gamelog_columns(
                fetch_player_gamelog(chosen_tm["id"], selected_season, _schema_v=4)
            )
            tm_played_dates = set(df_tm_games["Fecha"].tolist()) if not df_tm_games.empty else set()

            df_without = df_games[~df_games["Fecha"].isin(tm_played_dates)].copy()
            df_with = df_games[df_games["Fecha"].isin(tm_played_dates)].copy()

            if df_without.empty:
                st.info(
                    f"**{chosen_tm['name']}** estuvo presente en todos los partidos disputados por "
                    f"**{player_obj['name']}** en {season_label} (0 juegos sin él)."
                )
            else:
                st.success(
                    f"📊 **Impacto en {player_obj['name']} SIN {chosen_tm['name']} ({len(df_without)} partidos) "
                    f"vs. CON él ({len(df_with)} partidos):**"
                )
                on_off_rows = []
                for m_col, m_name in [
                    ("MIN", "Minutos"),
                    ("PTS", "Puntos"),
                    ("REB", "Rebotes"),
                    ("AST", "Asistencias"),
                    ("3PM", "Triples"),
                    ("PRA", "PRA"),
                    ("FGA", "Tiros Intentados (FGA)"),
                    ("Uso_36m", "Índice Uso (36m)"),
                ]:
                    val_out = float(df_without[m_col].mean())
                    val_in = float(df_with[m_col].mean()) if not df_with.empty else float(df_games[m_col].mean())
                    diff_v = val_out - val_in
                    on_off_rows.append(
                        {
                            "Métrica": m_name,
                            f"SIN {chosen_tm['name']} ({len(df_without)} PJ)": round(val_out, 1),
                            f"CON {chosen_tm['name']} ({len(df_with)} PJ)": round(val_in, 1),
                            "Diferencia (Bump)": f"{diff_v:+.1f}",
                        }
                    )
                st.dataframe(pd.DataFrame(on_off_rows), use_container_width=True, hide_index=True)

    st.divider()

    st.markdown("### 🎲 Simulador de Minutos (*What-If*) y Motor Monte Carlo (10,000 Escenarios)")
    st.caption(
        "El deslizador inicia con los **minutos proyectados para el próximo partido** (ajustados por bajas OUT y contexto). "
        "Puedes moverlo manualmente para simular escenarios extremos."
    )

    mc_c1, mc_c2 = st.columns([1.25, 2.25])

    with mc_c1:
        mc_metric = st.selectbox(
            "Estadística a simular (Monte Carlo)",
            ["PTS", "REB", "AST", "PRA", "PR", "PA", "RA", "3PM", "STOCKS"],
            index=3,
            key="mc_metric_sel",
        )
        default_mins = next_game_proj_ctx["recommended_minutes"]

        proj_minutes = st.slider(
            "Minutos esperados para el próximo partido",
            min_value=8.0,
            max_value=44.0,
            value=default_mins,
            step=0.5,
            key="mc_minutes_slider",
        )

        default_mc_line = round(float(df_filtered[mc_metric].mean()) * 2) / 2
        mc_line = st.number_input(
            f"Línea a evaluar ({mc_metric})",
            min_value=0.0,
            max_value=100.0,
            value=max(0.5, default_mc_line - 0.5),
            step=0.5,
            key="mc_line_input",
        )

        base_min_mult = next_game_proj_ctx["multipliers"].get("MIN", 1.0)
        metric_mult = next_game_proj_ctx["multipliers"].get(mc_metric, 1.0)
        rate_ctx_mult = metric_mult / base_min_mult if base_min_mult > 0 else 1.0

        mc_res = run_monte_carlo_minutes_sim(
            df_filtered,
            mc_metric,
            mc_line,
            projected_minutes=proj_minutes,
            weight_recent=recent_weight,
            n_sims=10000,
            rate_multiplier=rate_ctx_mult,
        )

        st.markdown(
            f"**Tasa ajustada:** `{mc_res['rate_per_min']} {mc_metric}/min`  •  "
            f"**Media 2 Etapas:** `{mc_res['two_stage_mean']}`"
        )
        m_p1, m_p2 = st.columns(2)
        m_p1.metric(
            f"MC OVER {mc_line}",
            f"{mc_res['prob_over']}%",
            f"Cuota justa: {mc_res['fair_odds_over']}",
        )
        m_p2.metric(
            f"MC UNDER {mc_line}",
            f"{mc_res['prob_under']}%",
            f"Cuota justa: {mc_res['fair_odds_under']}",
        )
        st.info(
            f"**Rango 80% de Confianza (P10 – P90):** `{mc_res['p10']}` a `{mc_res['p90']}` {mc_metric}  "
            f"(Mediana simulada: `{mc_res['mc_median']}`)"
        )

    with mc_c2:
        fig_mc = go.Figure()
        fig_mc.add_trace(
            go.Histogram(
                x=mc_res["samples"],
                nbinsx=35,
                marker_color="#3B82F6",
                opacity=0.85,
                name="Simulaciones (10,000)",
            )
        )
        fig_mc.add_vline(
            x=mc_line,
            line_dash="dash",
            line_color="#FBBF24",
            line_width=2.5,
            annotation_text=f"Línea: {mc_line} (Over: {mc_res['prob_over']}%)",
            annotation_position="top right",
        )
        fig_mc.update_layout(
            title=f"Distribución Monte Carlo (10,000 escenarios) — {mc_metric} con {proj_minutes} min",
            xaxis_title=mc_metric,
            yaxis_title="Frecuencia (Escenarios)",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(17,24,39,0.5)",
            height=410,
            margin=dict(l=20, r=20, t=50, b=20),
            showlegend=False,
        )
        st.plotly_chart(fig_mc, use_container_width=True)

# =========================================================
# PESTAÑA 8: CORRELACIONES DE EQUIPO (SAME GAME PARLAY)
# =========================================================
with tab_sgp_corr:
    st.markdown("### 🔗 Matriz de Correlaciones del Equipo (Same Game Parlay / Combinadas)")
    st.caption(
        "Analiza cómo se mueven juntas las estadísticas de los principales jugadores de rotación "
        "en los mismos partidos para construir combinadas con sinergia positiva."
    )

    corr_metric = st.selectbox(
        "Métrica para analizar correlaciones del equipo",
        ["PRA", "PTS", "REB", "AST", "3PM"],
        index=0,
        key="sgp_corr_metric",
    )

    roster_tuple = tuple((p["id"], p["name"]) for p in roster)
    with st.spinner("Calculando matriz de correlación entre compañeros de rotación..."):
        corr_matrix, df_corr_pairs = build_team_correlation_matrix(
            selected_team_id, roster_tuple, selected_season, metric=corr_metric
        )

    if corr_matrix.empty:
        st.warning("No hay suficientes partidos compartidos entre los jugadores de rotación para calcular correlaciones.")
    else:
        sgp_c1, sgp_c2 = st.columns([1.3, 1.7])

        with sgp_c1:
            fig_heat = go.Figure(
                data=go.Heatmap(
                    z=corr_matrix.values,
                    x=list(corr_matrix.columns),
                    y=list(corr_matrix.index),
                    colorscale="RdBu_r",
                    zmin=-1.0,
                    zmax=1.0,
                    text=corr_matrix.values,
                    texttemplate="%{text:.2f}",
                )
            )
            fig_heat.update_layout(
                title=f"Mapa de Correlación ({corr_metric})",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.5)",
                height=420,
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_heat, use_container_width=True)

        with sgp_c2:
            st.markdown("**Pares de Compañeros y Efecto Condicional:**")
            st.dataframe(df_corr_pairs, use_container_width=True, hide_index=True)

# =========================================================
# PESTAÑA 9: ESCÁNER DE CUOTAS EV+ (NO-VIG) Y SIMULADOR MANUAL
# =========================================================
with tab_odds_ev:
    st.markdown("### 💰 Escáner de Cuotas y Detección de Errores (Value Bets / EV+ & No-Vig)")
    st.caption(
        "Compara las cuotas de las casas de apuestas contra la probabilidad del modelo ajustado al próximo partido, "
        "filtrando cuotas irreales de baja probabilidad (*longshots*) mediante **Calidad EV**."
    )

    use_next_game_adj_odds = st.checkbox(
        "Aplicar ajuste automático del próximo partido (Rival, Localía, B2B, Bajas OUT y Vegas)",
        value=True,
        key="toggle_next_game_adj_odds",
    )
    odds_mult_map = (
        next_game_proj_ctx["multipliers"]
        if (use_next_game_adj_odds and next_game_proj_ctx["has_context"])
        else None
    )

    filt_c1, filt_c2, filt_c3 = st.columns([1.4, 1.4, 1.6])
    with filt_c1:
        min_prob_filter = st.slider(
            "Probabilidad mínima del modelo (%)",
            min_value=10,
            max_value=75,
            value=45,
            step=5,
            help="Evita cuotas altas de baja probabilidad (longshots) que rara vez se cumplen.",
        )
    with filt_c2:
        max_odds_filter = st.number_input(
            "Cuota máxima permitida (Decimal)",
            min_value=1.20,
            max_value=25.0,
            value=2.60,
            step=0.10,
            help="Descarta cuotas extremadamente altas que las casas pagan por su baja probabilidad real.",
        )
    with filt_c3:
        only_ev_plus = st.checkbox(
            "Mostrar solo oportunidades con valor (EV+ > 0%)",
            value=False,
            key="only_ev_plus_chk",
        )

    if not active_odds_key:
        st.info(
            "🔑 **Modo sin API Key activa:** Puedes ingresar cuotas manualmente en el **Simulador de Líneas** de abajo "
            "para calcular el **EV%**, **No-Vig** y **Stake Kelly**, o configurar `ODDS_API_KEY` en los Secrets de Streamlit "
            "para escanear automáticamente DraftKings, FanDuel, BetMGM y otras casas."
        )
    else:
        col_opt1, col_opt2 = st.columns([1.5, 2.5])
        with col_opt1:
            regions_sel = st.selectbox(
                "Región de Casas de Apuestas",
                ["us,eu", "us", "eu", "uk"],
                index=0,
                help="'us,eu' incluye casas americanas (DraftKings, FanDuel, BetMGM) y europeas.",
            )
        with col_opt2:
            st.write("")
            scan_clicked = st.button("🔍 Escanear Cuotas y Buscar Errores (EV+)", type="primary")

        if scan_clicked:
            with st.spinner("Consultando líneas y cuotas de Player Props en tiempo real..."):
                events_list, status_msg = fetch_odds_api_events(active_odds_key)
                if not events_list:
                    st.error(status_msg or "No se encontraron partidos activos en The Odds API.")
                else:
                    team_nick = _normalize_text(selected_team_obj.get("nickname", "")) if selected_team_obj else ""
                    matched_event = None
                    for ev in events_list:
                        h_norm = _normalize_text(ev.get("home_team", ""))
                        a_norm = _normalize_text(ev.get("away_team", ""))
                        if team_nick and (team_nick in h_norm or team_nick in a_norm):
                            matched_event = ev
                            break

                    if not matched_event:
                        st.warning(
                            f"El equipo **{selected_team_obj['name']}** no tiene un partido abierto con mercados "
                            "de Player Props publicados en este momento."
                        )
                    else:
                        event_data, quota_msg = fetch_event_player_props(
                            active_odds_key, matched_event["id"], regions=regions_sel
                        )
                        st.caption(
                            f"Partido detectado: **{matched_event['away_team']} @ {matched_event['home_team']}**  •  {quota_msg}"
                        )

                        df_odds_scan = parse_and_scan_player_odds(
                            event_data,
                            player_obj["name"],
                            df_filtered,
                            weight_recent=recent_weight,
                            multipliers_map=odds_mult_map,
                        )

                        if df_odds_scan.empty:
                            st.warning(
                                f"Aún no hay cuotas publicadas específicamente para **{player_obj['name']}** en este partido."
                            )
                        else:
                            df_odds_scan = df_odds_scan[
                                (df_odds_scan["Prob. Modelo (%)"] >= float(min_prob_filter))
                                & (df_odds_scan["Cuota Casa"] <= float(max_odds_filter))
                            ].reset_index(drop=True)

                            if only_ev_plus:
                                df_odds_scan = df_odds_scan[df_odds_scan["EV (%)"] > 0.0].reset_index(drop=True)

                            if df_odds_scan.empty:
                                st.info(
                                    f"No hay cuotas que cumplan con Probabilidad >= {min_prob_filter}% y Cuota <= {max_odds_filter}."
                                )
                            else:
                                ev_count = int((df_odds_scan["EV (%)"] > 0.0).sum())
                                if ev_count > 0:
                                    best_bet = df_odds_scan.iloc[0]
                                    st.success(
                                        f"🚨 **Se detectaron {ev_count} cuotas EV+ realistas** para {player_obj['name']}. "
                                        f"Mejor oportunidad: **{best_bet['Mercado']} — {best_bet['Selección']}** en **{best_bet['Casa']}** "
                                        f"a cuota **{best_bet['Cuota Casa']}** (Prob. Modelo: **{best_bet['Prob. Modelo (%)']}%** | "
                                        f"**EV: +{best_bet['EV (%)']}%** | Edge Real: +{best_bet['Edge Real (%)']}%)."
                                    )
                                    if st.button("💾 Guardar Mejor Oportunidad EV+ en Bitácora", key="save_best_api_pick"):
                                        append_pick_to_journal(
                                            date_str=today_nba_date.strftime("%Y-%m-%d"),
                                            player=player_obj["name"],
                                            team=selected_team_obj.get("abbr", ""),
                                            market=best_bet["Mercado"],
                                            selection=best_bet["Selección"],
                                            book=best_bet["Casa"],
                                            odds_taken=best_bet["Cuota Casa"],
                                            model_prob=best_bet["Prob. Modelo (%)"],
                                            ev_pct=best_bet["EV (%)"],
                                            stake_u=max(0.25, best_bet["Stake Kelly (%)"]),
                                        )
                                        st.toast("Pick guardado en la Bitácora ROI / CLV.")
                                else:
                                    st.info("No se detectaron cuotas con EV+ bajo los filtros actuales.")

                                st.dataframe(df_odds_scan, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### 🎯 Simulador Personalizado de Líneas (Over / Under) y Evaluador Manual No-Vig")

    sim_col1, sim_col2 = st.columns([1.25, 2.25])

    available_metrics = ["PTS", "REB", "AST", "PRA", "PR", "PA", "RA", "3PM", "STOCKS", "STL", "BLK"]

    with sim_col1:
        selected_metric = st.selectbox("Estadística a evaluar", available_metrics, index=0)
        selected_mult = odds_mult_map.get(selected_metric, 1.0) if odds_mult_map else 1.0
        default_line = round(float(df_filtered[selected_metric].mean()) * selected_mult * 2) / 2
        target_line = st.number_input(
            f"Línea objetivo ({selected_metric})",
            min_value=0.0,
            max_value=100.0,
            value=max(0.5, default_line - 0.5),
            step=0.5,
        )

        sim_results = calculate_prop_probabilities(
            df_filtered,
            selected_metric,
            target_line,
            weight_recent=recent_weight,
            context_multiplier=selected_mult,
        )

        st.markdown(
            f"**Modelo:** `{sim_results['model_used']}`  •  "
            f"**Proy. Base:** `{sim_results['base_mean']}` → **Proy. Próx. Partido:** `{sim_results['projected_mean']}`"
        )

        p_col1, p_col2 = st.columns(2)
        p_col1.metric(
            f"Prob. OVER {target_line}",
            f"{sim_results['prob_over']}%",
            f"Cuota justa: {sim_results['fair_odds_over']}",
        )
        p_col2.metric(
            f"Prob. UNDER {target_line}",
            f"{sim_results['prob_under']}%",
            f"Cuota justa: {sim_results['fair_odds_under']}",
        )

        st.markdown("**Comprobar cuota de tu casa de apuestas (Análisis No-Vig y Riesgo):**")
        odds_in1, odds_in2 = st.columns(2)
        book_odds_over = odds_in1.number_input(
            "Cuota OVER (Decimal)", min_value=1.01, max_value=50.0, value=1.87, step=0.02
        )
        book_odds_under = odds_in2.number_input(
            "Cuota UNDER (Decimal)", min_value=1.01, max_value=50.0, value=1.87, step=0.02
        )

        ev_over = evaluate_bet_value(sim_results["prob_over"], book_odds_over)
        ev_under = evaluate_bet_value(sim_results["prob_under"], book_odds_under)
        nv_manual = compute_no_vig_pair(book_odds_over, book_odds_under)

        st.caption(
            f"Comisión (Vig) de la casa: **{nv_manual['vig_pct']}%**  •  "
            f"Prob. No-Vig Mercado: Over **{nv_manual['novig_prob_over']}%** / Under **{nv_manual['novig_prob_under']}%**"
        )

        if ev_over["is_value"]:
            if ev_over["is_realistic_value"] and book_odds_over <= max_odds_filter:
                st.success(
                    f"✅ **VALOR SÓLIDO EN OVER {target_line}:** Prob. **{sim_results['prob_over']}%** | "
                    f"EV **+{ev_over['ev_pct']}%** | Edge **+{ev_over['edge_pct']}%** | "
                    f"Stake Kelly 1/4: **{ev_over['kelly_quarter_pct']}%**"
                )
            else:
                st.warning(
                    f"⚠️ **LONGSHOT EV+ EN OVER {target_line} (Alta Varianza):** La cuota **{book_odds_over}** paga bien "
                    f"(EV **+{ev_over['ev_pct']}%**), pero la probabilidad real es baja (**{sim_results['prob_over']}%**). "
                    f"Stake reducido Kelly 1/8: **{ev_over['kelly_quarter_pct']}%**"
                )
            if st.button("💾 Registrar OVER en Bitácora", key="save_manual_over"):
                append_pick_to_journal(
                    date_str=today_nba_date.strftime("%Y-%m-%d"),
                    player=player_obj["name"],
                    team=selected_team_obj.get("abbr", ""),
                    market=selected_metric,
                    selection=f"Over {target_line}",
                    book="Manual",
                    odds_taken=book_odds_over,
                    model_prob=sim_results["prob_over"],
                    ev_pct=ev_over["ev_pct"],
                    stake_u=max(0.25, ev_over["kelly_quarter_pct"]),
                )
                st.toast("Pick OVER registrado en Bitácora.")
        elif ev_under["is_value"]:
            if ev_under["is_realistic_value"] and book_odds_under <= max_odds_filter:
                st.success(
                    f"✅ **VALOR SÓLIDO EN UNDER {target_line}:** Prob. **{sim_results['prob_under']}%** | "
                    f"EV **+{ev_under['ev_pct']}%** | Edge **+{ev_under['edge_pct']}%** | "
                    f"Stake Kelly 1/4: **{ev_under['kelly_quarter_pct']}%**"
                )
            else:
                st.warning(
                    f"⚠️ **LONGSHOT EV+ EN UNDER {target_line} (Alta Varianza):** La cuota **{book_odds_under}** paga bien "
                    f"(EV **+{ev_under['ev_pct']}%**), pero la probabilidad real es baja (**{sim_results['prob_under']}%**). "
                    f"Stake reducido Kelly 1/8: **{ev_under['kelly_quarter_pct']}%**"
                )
            if st.button("💾 Registrar UNDER en Bitácora", key="save_manual_under"):
                append_pick_to_journal(
                    date_str=today_nba_date.strftime("%Y-%m-%d"),
                    player=player_obj["name"],
                    team=selected_team_obj.get("abbr", ""),
                    market=selected_metric,
                    selection=f"Under {target_line}",
                    book="Manual",
                    odds_taken=book_odds_under,
                    model_prob=sim_results["prob_under"],
                    ev_pct=ev_under["ev_pct"],
                    stake_u=max(0.25, ev_under["kelly_quarter_pct"]),
                )
                st.toast("Pick UNDER registrado en Bitácora.")
        else:
            st.caption(
                f"Sin valor matemático (EV Over: {ev_over['ev_pct']}% | EV Under: {ev_under['ev_pct']}%)."
            )

        st.info(
            f"**Hit Rate Histórico (Superó {target_line}):**\n"
            f"- Temporada: **{sim_results['hit_rate_all']}%** ({int((df_filtered[selected_metric] > target_line).sum())}/{len(df_filtered)})\n"
            f"- Últimos 10: **{sim_results['hit_rate_l10']}%**\n"
            f"- Últimos 5: **{sim_results['hit_rate_l5']}%**"
        )

    with sim_col2:
        plot_df = df_filtered.head(sample_window).iloc[::-1].copy()
        plot_df["Etiqueta"] = plot_df["Fecha"].str[5:] + " " + plot_df["Rival"]

        bar_colors = [
            "#10B981" if val > target_line else "#EF4444"
            for val in plot_df[selected_metric]
        ]

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=plot_df["Etiqueta"],
                y=plot_df[selected_metric],
                marker_color=bar_colors,
                text=plot_df[selected_metric],
                textposition="outside",
                name=selected_metric,
            )
        )

        fig.add_hline(
            y=target_line,
            line_dash="dash",
            line_color="#FBBF24",
            line_width=2.5,
            annotation_text=f"Línea: {target_line}",
            annotation_position="top left",
        )

        fig.add_hline(
            y=sim_results["projected_mean"],
            line_dash="dot",
            line_color="#38BDF8",
            line_width=2,
            annotation_text=f"Proy. Próx. Partido: {sim_results['projected_mean']}",
            annotation_position="bottom right",
        )

        fig.update_layout(
            title=f"Últimos {len(plot_df)} partidos — {selected_metric} vs. Línea {target_line}",
            xaxis_title="Partido",
            yaxis_title=selected_metric,
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(17,24,39,0.5)",
            height=470,
            margin=dict(l=20, r=20, t=50, b=20),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)

# =========================================================
# PESTAÑA 10: BITÁCORA DE RENDIMIENTO (ROI / CLV)
# =========================================================
with tab_journal:
    st.markdown("### 📒 Bitácora de Picks EV+ y Auditoría de Rendimiento (ROI & CLV)")
    st.caption(
        "Registra tus selecciones con valor positivo, actualiza su estado (`Ganada`, `Perdida`, `Nula`) "
        "y registra la cuota de cierre para medir tu **Closing Line Value (CLV%)** y **ROI**."
    )

    j_up_col, j_dl_col = st.columns([2, 1])
    with j_up_col:
        uploaded_journal = st.file_uploader(
            "Restaurar bitácora previa desde archivo CSV",
            type=["csv"],
            key="upload_journal_csv",
        )
        if uploaded_journal is not None:
            try:
                loaded_df = pd.read_csv(uploaded_journal)
                if set(JOURNAL_COLUMNS).issubset(set(loaded_df.columns)):
                    st.session_state["bet_journal"] = loaded_df[JOURNAL_COLUMNS].copy()
                    st.success("Bitácora restaurada correctamente.")
                else:
                    st.error("El archivo CSV no contiene las columnas requeridas de la bitácora.")
            except Exception as exc:
                st.error(f"Error al leer el archivo CSV: {exc}")

    df_j = st.session_state["bet_journal"].copy()

    if df_j.empty:
        st.info(
            "Aún no tienes picks registrados en esta sesión. Puedes guardar picks directamente desde la pestaña "
            "**🏆 Selecciones Élite (2 por Juego)** o **💰 Cuotas EV+ (No-Vig) y Simulador**."
        )
    else:
        edited_j = st.data_editor(
            df_j,
            use_container_width=True,
            hide_index=True,
            num_rows="dynamic",
            column_config={
                "Estado": st.column_config.SelectboxColumn(
                    "Estado",
                    options=["Pendiente", "Ganada", "Perdida", "Nula"],
                    required=True,
                ),
                "Cuota Tomada": st.column_config.NumberColumn("Cuota Tomada", format="%.2f"),
                "Cuota Cierre": st.column_config.NumberColumn("Cuota Cierre", format="%.2f"),
                "Stake (u)": st.column_config.NumberColumn("Stake (u)", format="%.2f"),
            },
            key="journal_data_editor",
        )
        st.session_state["bet_journal"] = edited_j.copy()

        calc_df = edited_j.copy()
        calc_df["CLV (%)"] = np.where(
            calc_df["Cuota Cierre"] > 1.0,
            ((calc_df["Cuota Tomada"] / calc_df["Cuota Cierre"]) - 1.0) * 100.0,
            0.0,
        ).round(2)

        def _compute_profit(row) -> float:
            st_val = str(row["Estado"])
            stake = float(row["Stake (u)"])
            odds = float(row["Cuota Tomada"])
            if st_val == "Ganada":
                return round(stake * (odds - 1.0), 2)
            if st_val == "Perdida":
                return round(-stake, 2)
            return 0.0

        calc_df["Beneficio (u)"] = calc_df.apply(_compute_profit, axis=1)

        settled = calc_df[calc_df["Estado"].isin(["Ganada", "Perdida"])]
        total_staked = float(settled["Stake (u)"].sum())
        net_profit = float(settled["Beneficio (u)"].sum())
        roi_pct = (net_profit / total_staked * 100.0) if total_staked > 0 else 0.0
        win_rate = (float((settled["Estado"] == "Ganada").mean() * 100.0)) if not settled.empty else 0.0
        avg_clv = float(calc_df["CLV (%)"].mean()) if not calc_df.empty else 0.0

        jk1, jk2, jk3, jk4, jk5 = st.columns(5)
        jk1.metric("Picks Totales", f"{len(calc_df)}")
        jk2.metric("Win Rate (Resueltos)", f"{win_rate:.1f}%")
        jk3.metric("Beneficio Neto", f"{net_profit:+.2f} u")
        jk4.metric("ROI / Yield", f"{roi_pct:+.1f}%")
        jk5.metric("CLV Promedio", f"{avg_clv:+.2f}%")

        if not settled.empty:
            equity_df = settled.iloc[::-1].copy()
            equity_df["Acumulado (u)"] = equity_df["Beneficio (u)"].cumsum()
            fig_eq = go.Figure()
            fig_eq.add_trace(
                go.Scatter(
                    x=list(range(1, len(equity_df) + 1)),
                    y=equity_df["Acumulado (u)"],
                    mode="lines+markers",
                    line=dict(color="#10B981", width=2.5),
                    name="Beneficio Acumulado (u)",
                )
            )
            fig_eq.update_layout(
                title="Curva de Rendimiento Acumulado (Unidades)",
                xaxis_title="Número de Pick Resuelto",
                yaxis_title="Unidades (u)",
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(17,24,39,0.5)",
                height=320,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            st.plotly_chart(fig_eq, use_container_width=True)

        with j_dl_col:
            st.write("")
            j_csv = edited_j.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Respaldar Bitácora en CSV",
                data=j_csv,
                file_name=f"NBA_Bitacora_EV_{today_nba_date.strftime('%Y%m%d')}.csv",
                mime="text/csv",
                key="download_journal_csv",
            )

# =========================================================
# PESTAÑA 11: GAME LOG COMPLETO Y EXPORTACIÓN CSV
# =========================================================
with tab_gamelog:
    st.markdown("### 📋 Registro Completo de Partidos (Game Log)")

    preferred_cols = [
        "Fecha", "Rival", "Localía", "Descanso", "Resultado", "MIN",
        "PTS", "REB", "AST", "PRA", "3PM", "3PA", "3P%",
        "FGM", "FGA", "FG%", "STL", "BLK", "TOV", "Uso_36m"
    ]
    display_cols = [c for c in preferred_cols if c in df_filtered.columns]

    st.dataframe(df_filtered[display_cols], use_container_width=True, hide_index=True)

    csv_bytes = df_filtered[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Descargar estadísticas en CSV",
        data=csv_bytes,
        file_name=f"{player_obj['name'].replace(' ', '_')}_NBA_{selected_season}.csv",
        mime="text/csv",
    )
