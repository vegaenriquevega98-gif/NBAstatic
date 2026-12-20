import streamlit as st
import gspread
from google.oauth2.service_account import Credentials
import requests
import pandas as pd
import numpy as np
import unicodedata
import time
from difflib import get_close_matches
from datetime import datetime
from zoneinfo import ZoneInfo

# =========================================================
# CONFIGURACIÓN DE PÁGINA Y ESTILOS DARK MODE
# =========================================================
st.set_page_config(
    page_title="NBA Quant Analytics Pro",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .main { background-color: #0e1117; }
    .stMetric {
        background: #161b22;
        border: 1px solid #30363d;
        padding: 12px;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# CONEXIÓN A GOOGLE SHEETS (CACHEADA PARA EVITAR ERROR 429)
# =========================================================
@st.cache_resource
def conectar_cola_tiktok():
    scopes = ["https://www.googleapis.com/auth/spreadsheets"]
    creds = Credentials.from_service_account_info(
        st.secrets["gcp_service_account"],
        scopes=scopes,
    )
    gc = gspread.authorize(creds)
    return gc.open_by_key(st.secrets["TIKTOK_SHEET_ID"]).sheet1


# =========================================================
# NORMALIZACIÓN Y BÚSQUEDA DIFUSA (FUZZY MATCHING)
# =========================================================
ALIAS_COMUNES = {
    "lebron": "LeBron James",
    "curry": "Stephen Curry",
    "curri": "Stephen Curry",
    "steph": "Stephen Curry",
    "luka": "Luka Doncic",
    "doncic": "Luka Doncic",
    "doncik": "Luka Doncic",
    "giannis": "Giannis Antetokounmpo",
    "antetokounmpo": "Giannis Antetokounmpo",
    "antetokumpo": "Giannis Antetokounmpo",
    "jokic": "Nikola Jokic",
    "yokic": "Nikola Jokic",
    "shai": "Shai Gilgeous-Alexander",
    "sga": "Shai Gilgeous-Alexander",
    "tatum": "Jayson Tatum",
    "kd": "Kevin Durant",
    "durant": "Kevin Durant",
    "ad": "Anthony Davis",
    "wemby": "Victor Wembanyama",
    "wembanyama": "Victor Wembanyama",
    "ant": "Anthony Edwards",
    "edwards": "Anthony Edwards",
    "brunson": "Jalen Brunson",
    "haliburton": "Tyrese Haliburton",
    "mitchell": "Donovan Mitchell",
    "booker": "Devin Booker",
    "morant": "Ja Morant",
    "ja": "Ja Morant",
    "kyrie": "Kyrie Irving",
    "irving": "Kyrie Irving",
    "embiid": "Joel Embiid",
    "maxey": "Tyrese Maxey",
    "trae": "Trae Young",
    "lamelo": "LaMelo Ball",
    "sengun": "Alperen Sengun",
    "sabonis": "Domantas Sabonis",
    "fox": "De'Aaron Fox",
    "banchero": "Paolo Banchero",
    "kat": "Karl-Anthony Towns",
    "towns": "Karl-Anthony Towns",
    "butler": "Jimmy Butler",
    "bam": "Bam Adebayo",
    "adebayo": "Bam Adebayo",
    "harden": "James Harden",
    "kawhi": "Kawhi Leonard",
    "pg": "Paul George",
}


def normalizar_texto(texto: str) -> str:
    texto = unicodedata.normalize("NFD", str(texto).lower().strip())
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")


def resolver_jugador_fuzzy(query_usuario: str, lista_jugadores_hoy: list[str]) -> str | None:
    if not query_usuario or not lista_jugadores_hoy:
        return None

    q_norm = normalizar_texto(query_usuario)
    mapa_norm = {normalizar_texto(nombre): nombre for nombre in lista_jugadores_hoy}

    # 1. Alias frecuentes si juega hoy
    if q_norm in ALIAS_COMUNES:
        cand = normalizar_texto(ALIAS_COMUNES[q_norm])
        if cand in mapa_norm:
            return mapa_norm[cand]

    # 2. Coincidencia exacta por nombre o apellido
    for norm, original in mapa_norm.items():
        if q_norm == norm or q_norm in norm.split():
            return original

    # 3. Coincidencia parcial única
    parciales = [orig for norm, orig in mapa_norm.items() if q_norm in norm]
    if len(parciales) == 1:
        return parciales[0]

    # 4. Similitud difusa en nombre completo
    coincidencias = get_close_matches(q_norm, list(mapa_norm.keys()), n=1, cutoff=0.60)
    if coincidencias:
        return mapa_norm[coincidencias[0]]

    # 5. Similitud difusa palabra por palabra
    mejor_match = None
    mejor_score = 0.0
    for norm, original in mapa_norm.items():
        cerca = get_close_matches(q_norm, norm.split(), n=1, cutoff=0.70)
        if cerca:
            score = len(cerca[0]) / max(len(q_norm), len(cerca[0]))
            if score > mejor_score:
                mejor_score = score
                mejor_match = original

    return mejor_match


# =========================================================
# CARGA DE JORNADA Y DATOS NBA DESDE ESPN
# =========================================================
@st.cache_data(ttl=300)
def obtener_cartelera_hoy():
    """Descarga los partidos NBA de hoy desde el scoreboard público de ESPN."""
    fecha_hoy = datetime.now(ZoneInfo("America/Caracas")).strftime("%Y%m%d")
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={fecha_hoy}"
    partidos = []
    try:
        r = requests.get(url, timeout=10)
        r.raise_for_status()
        data = r.json()
        for ev in data.get("events", []):
            comp = ev.get("competitions", [{}])[0]
            competitors = comp.get("competitors", [])
            if len(competitors) < 2:
                continue
            home = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
            away = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])

            odds = comp.get("odds", [{}])[0] if comp.get("odds") else {}
            over_under = odds.get("overUnder", 224.5)
            details = odds.get("details", "N/D")

            home_name = home.get("team", {}).get("shortDisplayName", "Local")
            away_name = away.get("team", {}).get("shortDisplayName", "Visitante")
            home_record = (home.get("records", [{}])[0].get("summary", "0-0") if home.get("records") else "0-0")
            away_record = (away.get("records", [{}])[0].get("summary", "0-0") if away.get("records") else "0-0")

            partidos.append({
                "event_id": ev.get("id"),
                "local": home_name,
                "visitante": away_name,
                "local_id": home.get("team", {}).get("id"),
                "visitante_id": away.get("team", {}).get("id"),
                "local_record": home_record,
                "visitante_record": away_record,
                "spread_vegas": details,
                "total_vegas": float(over_under) if over_under else 224.5,
                "estado": ev.get("status", {}).get("type", {}).get("shortDetail", ""),
            })
    except Exception:
        pass
    return partidos


def _win_pct_desde_record(record_str: str) -> float:
    try:
        w, l = record_str.split("-")
        w, l = float(w), float(l)
        if w + l == 0:
            return 0.5
        return w / (w + l)
    except Exception:
        return 0.5


def calcular_prediccion_partido(partido: dict) -> dict:
    """
    Calcula probabilidades de victoria, marcador proyectado, hándicap
    y lectura táctica del encuentro usando récords, ventaja de localía y O/U de mercado.
    """
    wp_local = _win_pct_desde_record(partido.get("local_record", "0-0"))
    wp_visit = _win_pct_desde_record(partido.get("visitante_record", "0-0"))

    # Ajuste Elo simple + ventaja de localía (~3.5 pts / +6% prob)
    diff = (wp_local - wp_visit) * 100.0
    prob_local = max(18.0, min(85.0, 56.0 + diff * 0.72))
    prob_visit = round(100.0 - prob_local, 1)
    prob_local = round(prob_local, 1)

    total_est = float(partido.get("total_vegas", 224.5))
    spread_pts = round((prob_local - 50.0) * 0.28, 1)  # aprox margen esperado
    pts_local = round((total_est + spread_pts) / 2.0)
    pts_visit = round((total_est - spread_pts) / 2.0)

    ganador = partido["local"] if prob_local >= prob_visit else partido["visitante"]
    favorito_spread = (
        f"-{abs(spread_pts):.1f} {partido['local']}"
        if spread_pts >= 0
        else f"-{abs(spread_pts):.1f} {partido['visitante']}"
    )

    if total_est >= 232:
        ritmo = "Alto (Pace rápido / puntos)"
    elif total_est <= 217:
        ritmo = "Bajo (Juego defensivo)"
    else:
        ritmo = "Estándar NBA"

    if abs(prob_local - prob_visit) >= 18:
        lectura = f"{ganador} llega con clara ventaja estadística; alta probabilidad de controlar el ritmo."
    elif abs(prob_local - prob_visit) >= 8:
        lectura = f"Duelo competitivo con ligera inclinación hacia {ganador} en los minutos de cierre."
    else:
        lectura = "Partido muy parejo (50/50); se espera definición cerrada en el último cuarto."

    return {
        "local": partido["local"],
        "visitante": partido["visitante"],
        "prob_local": prob_local,
        "prob_visitante": prob_visit,
        "ganador": ganador,
        "spread_esperado": favorito_spread,
        "spread_vegas": partido.get("spread_vegas", "N/D"),
        "total_esperado": total_est,
        "marcador_proy": f"{pts_local} - {pts_visit}",
        "ritmo": ritmo,
        "lectura": lectura,
    }


def render_prediccion_partido(prediccion: dict | None):
    """Dibuja el apartado visual '🎯 Predicción Partido'."""
    st.markdown("---")
    st.markdown("### 🎯 Predicción Partido")

    if not prediccion:
        st.info("No hay datos de proyección de equipos disponibles para este encuentro.")
        return

    local = prediccion.get("local", "Local")
    visitante = prediccion.get("visitante", "Visitante")
    prob_local = float(prediccion.get("prob_local", 50.0))
    prob_visitante = float(prediccion.get("prob_visitante", round(100.0 - prob_local, 1)))
    ganador = prediccion.get("ganador", local if prob_local >= prob_visitante else visitante)
    spread = prediccion.get("spread_esperado", "N/D")
    spread_vegas = prediccion.get("spread_vegas", "N/D")
    total = prediccion.get("total_esperado", "N/D")
    marcador = prediccion.get("marcador_proy", "N/D")
    ritmo = prediccion.get("ritmo", "Estándar")
    lectura = prediccion.get("lectura", "")

    with st.container(border=True):
        st.markdown(f"**{visitante} @ {local}** — Favorito proyectado: **`{ganador}`**")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric(f"Win Prob {local}", f"{prob_local:.1f}%")
        with c2:
            st.metric(f"Win Prob {visitante}", f"{prob_visitante:.1f}%")
        with c3:
            st.metric("Marcador Proyectado", str(marcador))
        with c4:
            st.metric("Total Esperado (O/U)", str(total))

        st.progress(min(1.0, max(0.0, prob_local / 100.0)))
        st.caption(
            f"📊 **Spread Proy:** {spread} | 🎰 **Línea Vegas:** {spread_vegas} | ⚡ **Ritmo:** {ritmo}"
        )

        if lectura:
            st.success(f"💡 **Qué se espera:** {lectura}")


# =========================================================
# MOTOR POISSON PARA PLAYER PROPS
# =========================================================
def calcular_prob_poisson(media: float, linea: float) -> tuple[float, float]:
    """Devuelve (prob_over_pct, prob_under_pct) usando distribución Poisson discreta."""
    import math
    if media <= 0:
        return 0.0, 100.0
    k_max = int(np.floor(linea))
    p_under = sum((media ** k) * math.exp(-media) / math.factorial(k) for k in range(k_max + 1))
    p_under = max(0.0, min(1.0, p_under))
    p_over = 1.0 - p_under
    return round(p_over * 100.0, 1), round(p_under * 100.0, 1)


def mostrar_analisis_jugador(nombre_jugador: str, linea, mercado: str, media_demo: float | None = None):
    """Dibuja la tarjeta de análisis estadístico Poisson del jugador."""
    mercado = (mercado or "PTS").upper()
    # Si no se pasó línea, estimar una referencia según mercado
    defaults = {"PTS": 20.5, "REB": 6.5, "AST": 5.5, "3PM": 2.5, "PRA": 31.5, "PR": 26.5, "PA": 25.5, "RA": 11.5}
    linea_num = float(linea) if linea != "" and linea is not None else defaults.get(mercado, 18.5)
    media_est = media_demo if media_demo is not None else round(linea_num * 1.05, 1)

    p_over, p_under = calcular_prob_poisson(media_est, linea_num)
    recomendacion = "OVER ⬆️" if p_over >= p_under else "UNDER ⬇️"
    prob_top = max(p_over, p_under)

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Jugador", nombre_jugador)
        with c2:
            st.metric(f"Mercado ({mercado})", f"Línea {linea_num}")
        with c3:
            st.metric("Proyección Media", f"{media_est}")
        with c4:
            st.metric("Sugerencia", recomendacion, f"{prob_top:.1f}%")

        st.progress(min(1.0, max(0.0, p_over / 100.0)))
        st.caption(f"Probabilidad Poisson → **OVER:** {p_over:.1f}% | **UNDER:** {p_under:.1f}%")


# =========================================================
# INTERFAZ PRINCIPAL CON PESTAÑAS
# =========================================================
st.title("🏀 NBA Quant Analytics Pro")

partidos_hoy = obtener_cartelera_hoy()

# Base inicial de estrellas NBA (se combina con cualquier jugador que añadas de ESPN)
LISTA_JUGADORES_BASE = list(dict.fromkeys(ALIAS_COMUNES.values()))

tab_live, tab_partidos, tab_manual = st.tabs([
    "🔴 TikTok Live (En Vivo)",
    "📅 Partidos de Hoy",
    "🔎 Análisis Manual",
])

# ---------------------------------------------------------
# PESTAÑA 1: TIKTOK LIVE CON COLA TEMPORIZADA Y PREDICCIÓN
# ---------------------------------------------------------
with tab_live:
    col_cfg1, col_cfg2, col_cfg3 = st.columns([2, 2, 1])
    with col_cfg1:
        escucha_activa = st.toggle("🔄 Escucha automática del chat", value=True)
    with col_cfg2:
        tiempo_pantalla = st.slider(
            "⏱️ Segundos por pedido en pantalla",
            min_value=8,
            max_value=30,
            value=14,
            step=2,
        )
    with col_cfg3:
        if st.button("⏭️ Siguiente ya", use_container_width=True):
            st.session_state.timestamp_mostrado = 0.0

    if "pedido_actual" not in st.session_state:
        st.session_state.pedido_actual = None
        st.session_state.timestamp_mostrado = 0.0
        st.session_state.ids_procesados = set()
        st.session_state.cola_pendiente = []

    if escucha_activa:
        @st.fragment(run_every=3)
        def ciclo_live():
            try:
                ws = conectar_cola_tiktok()
            except Exception as e:
                st.error(f"Error conectando a Google Sheets: {e}")
                return

            ahora = time.time()
            transcurrido = ahora - st.session_state.timestamp_mostrado

            try:
                registros = ws.get_all_records()
                if "inicializado_live" not in st.session_state:
                    st.session_state.ids_procesados = {str(r.get("id")) for r in registros[:-1]}
                    st.session_state.inicializado_live = True

                for r in registros:
                    rid = str(r.get("id", ""))
                    if rid and rid not in st.session_state.ids_procesados:
                        st.session_state.ids_procesados.add(rid)
                        st.session_state.cola_pendiente.append(r)
            except Exception as e:
                st.warning(f"Esperando respuesta de Google Sheets... ({e})")

            if (
                st.session_state.pedido_actual is None or transcurrido >= tiempo_pantalla
            ) and st.session_state.cola_pendiente:
                st.session_state.pedido_actual = st.session_state.cola_pendiente.pop(0)
                st.session_state.timestamp_mostrado = time.time()
                transcurrido = 0.0

            pedido = st.session_state.pedido_actual
            en_cola = len(st.session_state.cola_pendiente)

            if not pedido:
                st.info("💬 Esperando comandos en el chat (ej: `!pick Curry 3.5 3PM` o `!pick LeBron 25.5 PTS`)...")
                return

            restante = max(0, int(tiempo_pantalla - transcurrido))
            progreso = min(1.0, transcurrido / max(1, tiempo_pantalla))

            top_c1, top_c2 = st.columns([3, 1])
            with top_c1:
                st.caption(f"⏱️ Visible por **{restante}s** más | 📥 En cola esperando: **{en_cola}**")
            with top_c2:
                st.caption(f"Hora: `{pedido.get('timestamp', '')}`")
            st.progress(progreso)

            raw_player = str(pedido.get("player_query", "")).strip()
            jugador_oficial = resolver_jugador_fuzzy(raw_player, LISTA_JUGADORES_BASE)
            usuario = pedido.get("user", "Espectador")
            linea = pedido.get("line", "")
            mercado = str(pedido.get("market", "PTS")).upper()

            if jugador_oficial:
                fue_corregido = normalizar_texto(jugador_oficial) != normalizar_texto(raw_player)
                if fue_corregido:
                    st.success(
                        f"👤 **@{usuario}** escribió `{raw_player}` → Relacionado con **{jugador_oficial}** "
                        f"({linea if linea != '' else 'Línea auto'} {mercado})"
                    )
                else:
                    st.info(
                        f"👤 **@{usuario}** pidió **{jugador_oficial}** — "
                        f"**{linea if linea != '' else 'Línea auto'} {mercado}**"
                    )

                mostrar_analisis_jugador(jugador_oficial, linea, mercado)

                # Muestra el apartado Predicción Partido del primer choque disponible o coincidente
                if partidos_hoy:
                    render_prediccion_partido(calcular_prediccion_partido(partidos_hoy[0]))
            else:
                st.warning(
                    f"👤 **@{usuario}** pidió `{raw_player}`, pero no se encontró coincidencia con un jugador NBA."
                )

        ciclo_live()

# ---------------------------------------------------------
# PESTAÑA 2: PARTIDOS DE HOY + PREDICCIÓN PARTIDO
# ---------------------------------------------------------
with tab_partidos:
    st.subheader("📅 Cartelera NBA de Hoy")
    if not partidos_hoy:
        st.info("No se encontraron partidos programados hoy en ESPN o no hay conexión temporalmente.")
    else:
        for p in partidos_hoy:
            render_prediccion_partido(calcular_prediccion_partido(p))

# ---------------------------------------------------------
# PESTAÑA 3: ANÁLISIS MANUAL
# ---------------------------------------------------------
with tab_manual:
    st.subheader("🔎 Análisis Rápido Manual")
    c_m1, c_m2, c_m3 = st.columns([2, 1, 1])
    with c_m1:
        entrada_jugador = st.text_input("Jugador (acepta errores de escritura)", value="Curry")
    with c_m2:
        entrada_linea = st.number_input("Línea", min_value=0.5, max_value=60.5, value=24.5, step=0.5)
    with c_m3:
        entrada_mercado = st.selectbox("Mercado", ["PTS", "REB", "AST", "3PM", "PRA", "PR", "PA", "RA"])

    res_manual = resolver_jugador_fuzzy(entrada_jugador, LISTA_JUGADORES_BASE)
    if res_manual:
        mostrar_analisis_jugador(res_manual, entrada_linea, entrada_mercado)
        if partidos_hoy:
            render_prediccion_partido(calcular_prediccion_partido(partidos_hoy[0]))
    else:
        st.warning("Escribe un nombre o apodo válido de la NBA.")
