import os
import time
import warnings
from datetime import datetime, timedelta, timezone
from threading import Thread

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore")

from flask import Flask
import joblib
import numpy as np
import pandas as pd
import requests
from scipy.stats import poisson
from sklearn.metrics import log_loss, accuracy_score
from sklearn.preprocessing import StandardScaler
import telebot
from xgboost import XGBClassifier
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ==========================================
# SERVIDOR FLASK OPTIMIZADO PARA RENDER
# ==========================================
app = Flask("")

@app.route("/")
def home():
    return "🤖 Bot de Predicciones de Fútbol Activo 24/7", 200

def run_flask():
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)

# ==========================================
# CONFIGURACIÓN DE CREDENCIALES Y ALMACENAMIENTO
# ==========================================
# Lee primero variables de entorno; si no existen, toma el valor de respaldo indicado.
API_KEY = (os.environ.get("FOOTBALL_API_KEY") or "40f348e5bd5646daa606c0096cb13fb2").strip()
TELEGRAM_TOKEN = (os.environ.get("TELEGRAM_TOKEN") or "9157614082:AAEuzLUkHrrMMHAmCM7Sp_hWXXRww_lE-EU").strip()

# Plan gratuito de Render: usa ./data (puedes subir allí tus CSV históricos a GitHub)
DATA_DIR = os.environ.get("DATA_DIR", "./data")
os.makedirs(DATA_DIR, exist_ok=True)

bot = telebot.TeleBot(TELEGRAM_TOKEN)

BASE_URL = "https://api.football-data.org/v4"
SEASONS_PAST = [2023, 2024, 2025]
CURRENT_SEASON = 2026

session = requests.Session()
session.headers.update({
    "X-Auth-Token": API_KEY,
    "Accept": "application/json",
    "User-Agent": "Mozilla/5.0 (compatible; SoccerBot/2.0)"
})

LIGAS_DISPONIBLES = {
    "CL": "Champions League",
    "PD": "Primera División (España)",
    "PL": "Premier League (Inglaterra)",
    "BL1": "Bundesliga (Alemania)",
    "SA": "Serie A (Italia)",
    "FL1": "Ligue 1 (Francia)",
    "DED": "Eredivisie (Países Bajos)",
    "PPL": "Primeira Liga (Portugal)",
    "ELC": "Championship (Inglaterra)",
    "BSA": "Campeonato Brasileiro Série A (Brasil)"
}

# ==========================================
# UTILIDADES DE MENSAJERÍA Y PETICIONES
# ==========================================
def enviar_mensaje_largo(chat_id, texto, limite_caracteres=3800):
    if len(texto) <= limite_caracteres:
        partes = [texto]
    else:
        partes = []
        bloques = texto.split("─────────────────────────────\n")
        parte_actual = ""
        for bloque in bloques:
            if len(parte_actual) + len(bloque) + 30 > limite_caracteres:
                partes.append(parte_actual)
                parte_actual = bloque + "─────────────────────────────\n"
            else:
                parte_actual += bloque + "─────────────────────────────\n"
        if parte_actual.strip():
            partes.append(parte_actual)

    for p in partes:
        if p.strip():
            try:
                bot.send_message(chat_id, p, parse_mode="Markdown")
            except Exception:
                bot.send_message(chat_id, p)
            time.sleep(0.3)

def fetch_json_con_reintentos(url, max_reintentos=3):
    for intento in range(max_reintentos):
        try:
            res = session.get(url, timeout=15, verify=False)
            if res.status_code == 200:
                return res.json(), 200
            if res.status_code == 429:
                time.sleep(12 * (intento + 1))
                continue
            return None, res.status_code
        except Exception:
            time.sleep(2)
    return None, 500

# ==========================================
# GESTIÓN DE DATOS Y CACHÉ PERSISTENTE EN CSV
# ==========================================
def get_historical_data_cached(league_code):
    csv_past = os.path.join(DATA_DIR, f"cache_{league_code}_historical.csv")
    csv_curr = os.path.join(DATA_DIR, f"cache_{league_code}_current_{CURRENT_SEASON}.csv")

    df_past = pd.DataFrame()
    if os.path.exists(csv_past):
        try:
            df_past = pd.read_csv(csv_past)
            df_past["utcDate"] = pd.to_datetime(df_past["utcDate"], utc=True)
        except Exception as e:
            print(f"Error leyendo CSV histórico de {league_code}: {e}")

    if df_past.empty:
        past_matches = []
        for s in SEASONS_PAST:
            url = f"{BASE_URL}/competitions/{league_code}/matches?season={s}&status=FINISHED"
            data_json, status = fetch_json_con_reintentos(url)
            if status == 200 and data_json:
                matches = data_json.get("matches", [])
                for m in matches:
                    hg = m["score"]["fullTime"]["home"]
                    ag = m["score"]["fullTime"]["away"]
                    if hg is not None and ag is not None:
                        past_matches.append({
                            "season": s,
                            "utcDate": m.get("utcDate"),
                            "home": m["homeTeam"]["name"],
                            "away": m["awayTeam"]["name"],
                            "h_g": int(hg),
                            "a_g": int(ag),
                        })
                print(f"-> Temporada {s} guardada para {league_code} ({len(matches)} partidos)")
            time.sleep(6.5)

        df_past = pd.DataFrame(past_matches)
        if not df_past.empty:
            df_past["utcDate"] = pd.to_datetime(df_past["utcDate"], utc=True)
            df_past = df_past.drop_duplicates(subset=["utcDate", "home", "away"]).sort_values("utcDate")
            df_past.to_csv(csv_past, index=False)

    df_curr = pd.DataFrame()
    actualizar_curr = True
    if os.path.exists(csv_curr):
        try:
            df_curr = pd.read_csv(csv_curr)
            df_curr["utcDate"] = pd.to_datetime(df_curr["utcDate"], utc=True)
            edad_horas = (time.time() - os.path.getmtime(csv_curr)) / 3600
            if edad_horas < 6 and not df_curr.empty:
                actualizar_curr = False
        except Exception:
            actualizar_curr = True

    if actualizar_curr:
        url_curr = f"{BASE_URL}/competitions/{league_code}/matches?season={CURRENT_SEASON}&status=FINISHED"
        data_json, status = fetch_json_con_reintentos(url_curr)
        if status == 200 and data_json:
            current_matches = []
            for m in data_json.get("matches", []):
                hg = m["score"]["fullTime"]["home"]
                ag = m["score"]["fullTime"]["away"]
                if hg is not None and ag is not None:
                    current_matches.append({
                        "season": CURRENT_SEASON,
                        "utcDate": m.get("utcDate"),
                        "home": m["homeTeam"]["name"],
                        "away": m["awayTeam"]["name"],
                        "h_g": int(hg),
                        "a_g": int(ag),
                    })
            if current_matches:
                df_curr = pd.DataFrame(current_matches)
                df_curr["utcDate"] = pd.to_datetime(df_curr["utcDate"], utc=True)
                df_curr = df_curr.drop_duplicates(subset=["utcDate", "home", "away"]).sort_values("utcDate")
                df_curr.to_csv(csv_curr, index=False)

    frames = [d for d in [df_past, df_curr] if not d.empty]
    if not frames:
        return pd.DataFrame()

    df_full = pd.concat(frames, ignore_index=True)
    df_full = df_full.drop_duplicates(subset=["utcDate", "home", "away"]).sort_values("utcDate").reset_index(drop=True)
    return df_full

# ==========================================
# INGENIERÍA DE CARACTERÍSTICAS SIN DATA LEAKAGE
# ==========================================
def extraer_features_equipo(df_hist, team_name, mean_h_g, mean_a_g, window=6):
    team_all = df_hist[(df_hist["home"] == team_name) | (df_hist["away"] == team_name)]
    if len(team_all) < 3:
        return {
            "gf_rec": (mean_h_g + mean_a_g) / 2,
            "ga_rec": (mean_h_g + mean_a_g) / 2,
            "pts_rec": 1.2,
            "gf_home": mean_h_g,
            "ga_home": mean_a_g,
            "gf_away": mean_a_g,
            "ga_away": mean_h_g,
        }

    recent = team_all.tail(window)
    gf_list, ga_list, pts_list = [], [], []
    for _, r in recent.iterrows():
        if r["home"] == team_name:
            gf, ga = r["h_g"], r["a_g"]
        else:
            gf, ga = r["a_g"], r["h_g"]
        gf_list.append(gf)
        ga_list.append(ga)
        pts_list.append(3.0 if gf > ga else (1.0 if gf == ga else 0.0))

    home_games = df_hist[df_hist["home"] == team_name].tail(window)
    away_games = df_hist[df_hist["away"] == team_name].tail(window)

    gf_home = home_games["h_g"].mean() if len(home_games) >= 2 else mean_h_g
    ga_home = home_games["a_g"].mean() if len(home_games) >= 2 else mean_a_g
    gf_away = away_games["a_g"].mean() if len(away_games) >= 2 else mean_a_g
    ga_away = away_games["h_g"].mean() if len(away_games) >= 2 else mean_h_g

    return {
        "gf_rec": float(np.mean(gf_list)),
        "ga_rec": float(np.mean(ga_list)),
        "pts_rec": float(np.mean(pts_list)),
        "gf_home": float(gf_home),
        "ga_home": float(ga_home),
        "gf_away": float(gf_away),
        "ga_away": float(ga_away),
    }

def construir_vector_partido(df_hist, h_team, a_team, window=6):
    mean_h_g = max(0.5, float(df_hist["h_g"].mean()))
    mean_a_g = max(0.5, float(df_hist["a_g"].mean()))

    fh = extraer_features_equipo(df_hist, h_team, mean_h_g, mean_a_g, window=window)
    fa = extraer_features_equipo(df_hist, a_team, mean_h_g, mean_a_g, window=window)

    att_h = (0.6 * fh["gf_home"] + 0.4 * fh["gf_rec"]) / mean_h_g
    def_h = (0.6 * fh["ga_home"] + 0.4 * fh["ga_rec"]) / mean_a_g
    att_a = (0.6 * fa["gf_away"] + 0.4 * fa["gf_rec"]) / mean_a_g
    def_a = (0.6 * fa["ga_away"] + 0.4 * fa["ga_rec"]) / mean_h_g

    lambda_h = float(np.clip(att_h * def_a * mean_h_g, 0.25, 4.2))
    lambda_a = float(np.clip(att_a * def_h * mean_a_g, 0.20, 4.0))

    vec = [
        fh["gf_rec"], fh["ga_rec"], fh["pts_rec"],
        fa["gf_rec"], fa["ga_rec"], fa["pts_rec"],
        fh["gf_home"], fh["ga_home"], fa["gf_away"], fa["ga_away"],
        fh["pts_rec"] - fa["pts_rec"],
        lambda_h, lambda_a, lambda_h - lambda_a
    ]
    return np.array(vec, dtype=float), lambda_h, lambda_a

def prepare_training_dataset(df, min_hist=30, window=6):
    X, y = [], []
    for i in range(min_hist, len(df)):
        df_sub = df.iloc[:i]
        h_team = df.iloc[i]["home"]
        a_team = df.iloc[i]["away"]
        hg = df.iloc[i]["h_g"]
        ag = df.iloc[i]["a_g"]

        vec, _, _ = construir_vector_partido(df_sub, h_team, a_team, window=window)
        target = 0 if hg > ag else (1 if hg == ag else 2)
        X.append(vec)
        y.append(target)

    return np.array(X), np.array(y)

# ==========================================
# POISSON, CÓRNERS Y MONTE CARLO COHERENTE
# ==========================================
def calcular_probabilidades_poisson(lambda_home, lambda_away, max_goles=8):
    prob_matrix = np.zeros((max_goles, max_goles))
    for i in range(max_goles):
        for j in range(max_goles):
            prob_matrix[i, j] = poisson.pmf(i, lambda_home) * poisson.pmf(j, lambda_away)

    p_home = np.sum(np.tril(prob_matrix, -1))
    p_draw = np.sum(np.diag(prob_matrix))
    p_away = np.sum(np.triu(prob_matrix, 1))
    total = p_home + p_draw + p_away
    return p_home / total, p_draw / total, p_away / total

def get_team_corners_history_estimated(df, team_name, mean_league_gf, window=6):
    team_matches = df[(df["home"] == team_name) | (df["away"] == team_name)]
    if len(team_matches) < 3:
        return 4.8, 4.7

    recent = team_matches.tail(window)
    gf_list, ga_list = [], []
    for _, row in recent.iterrows():
        if row["home"] == team_name:
            gf_list.append(row["h_g"])
            ga_list.append(row["a_g"])
        else:
            gf_list.append(row["a_g"])
            ga_list.append(row["h_g"])

    ratio_ataque = np.mean(gf_list) / max(0.5, mean_league_gf)
    ratio_defensa = np.mean(ga_list) / max(0.5, mean_league_gf)

    c_favor_est = max(2.5, min(8.5, 4.75 * (0.6 * ratio_ataque + 0.4)))
    c_contra_est = max(2.5, min(8.5, 4.50 * (0.6 * ratio_defensa + 0.4)))
    return c_favor_est, c_contra_est

def calcular_probabilidades_corners(lambda_corners, lineas=[7.5, 8.5, 9.5, 10.5, 11.5]):
    probs = {}
    for linea in lineas:
        k_max = int(np.floor(linea))
        prob_under = sum(poisson.pmf(k, lambda_corners) for k in range(k_max + 1))
        probs[f"+{linea}"] = (1 - prob_under) * 100
    return probs

def simular_partido_monte_carlo(lambda_home, lambda_away, lambda_corners, n_simulaciones=10000):
    rng = np.random.default_rng()
    goles_home_sim = rng.poisson(lambda_home, n_simulaciones)
    goles_away_sim = rng.poisson(lambda_away, n_simulaciones)
    corners_sim = rng.poisson(lambda_corners, n_simulaciones)

    marcadores = {}
    for h, a in zip(goles_home_sim, goles_away_sim):
        key = f"{h} - {a}"
        marcadores[key] = marcadores.get(key, 0) + 1

    sorted_marcadores = sorted(marcadores.items(), key=lambda x: x[1], reverse=True)
    marcador_top, conteo_top = sorted_marcadores[0]
    prob_marcador_top = (conteo_top / n_simulaciones) * 100

    marcador_alt1 = sorted_marcadores[1][0] if len(sorted_marcadores) > 1 else "0 - 0"
    prob_alt1 = (sorted_marcadores[1][1] / n_simulaciones) * 100 if len(sorted_marcadores) > 1 else 0.0

    marcador_alt2 = sorted_marcadores[2][0] if len(sorted_marcadores) > 2 else "1 - 1"
    prob_alt2 = (sorted_marcadores[2][1] / n_simulaciones) * 100 if len(sorted_marcadores) > 2 else 0.0

    total_goles_sim = goles_home_sim + goles_away_sim
    mejor_rango = (1, 2)
    mejor_prob = 0.0
    for low in range(0, 5):
        high = low + 1
        prob = np.mean((total_goles_sim >= low) & (total_goles_sim <= high)) * 100
        if prob > mejor_prob:
            mejor_prob = prob
            mejor_rango = (low, high)

    media_c = np.mean(corners_sim)
    std_c = np.std(corners_sim)
    lim_inf = max(0, int(np.floor(media_c - std_c)))
    lim_sup = int(np.ceil(media_c + std_c))
    prob_rango_c = np.mean((corners_sim >= lim_inf) & (corners_sim <= lim_sup)) * 100

    return {
        "marcador_top": marcador_top,
        "prob_marcador_top": prob_marcador_top,
        "marcador_alt1": marcador_alt1,
        "prob_alt1": prob_alt1,
        "marcador_alt2": marcador_alt2,
        "prob_alt2": prob_alt2,
        "rango_goles_txt": f"{mejor_rango[0]} a {mejor_rango[1]} goles",
        "prob_rango_goles": mejor_prob,
        "lim_inf_c": lim_inf,
        "lim_sup_c": lim_sup,
        "prob_rango_c": prob_rango_c
    }

# ==========================================
# ENTRENAMIENTO, VALIDACIÓN TEMPORAL Y REPORTE
# ==========================================
def verificar_antiguedad_modelo(ruta_archivo, dias_limite=7):
    if not os.path.exists(ruta_archivo):
        return True
    fecha_creacion = datetime.fromtimestamp(os.path.getmtime(ruta_archivo))
    return (datetime.now() - fecha_creacion) > timedelta(days=dias_limite)

def entrenar_o_cargar_modelo(league_code, X, y):
    bundle_path = os.path.join(DATA_DIR, f"modelo_bundle_{league_code}.pkl")
    if not verificar_antiguedad_modelo(bundle_path, dias_limite=7):
        try:
            return joblib.load(bundle_path)
        except Exception:
            pass

    split_idx = int(len(X) * 0.8)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)

    clases, conteos = np.unique(y_train, return_counts=True)
    pesos_clase = {c: (len(y_train) / (len(clases) * cnt)) ** 0.5 for c, cnt in zip(clases, conteos)}
    sample_weights = np.array([pesos_clase[label] for label in y_train])

    xgb = XGBClassifier(
        n_estimators=180,
        learning_rate=0.025,
        max_depth=2,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=42,
        eval_metric="mlogloss"
    )
    xgb.fit(X_train_sc, y_train, sample_weight=sample_weights)

    val_probs = xgb.predict_proba(X_val_sc)
    val_preds = np.argmax(val_probs, axis=1)
    val_logloss = float(log_loss(y_val, val_probs, labels=[0, 1, 2]))
    val_acc = float(accuracy_score(y_val, val_preds))

    scaler_full = StandardScaler()
    X_full_sc = scaler_full.fit_transform(X)
    clases_f, conteos_f = np.unique(y, return_counts=True)
    pesos_f = {c: (len(y) / (len(clases_f) * cnt)) ** 0.5 for c, cnt in zip(clases_f, conteos_f)}
    sw_full = np.array([pesos_f[label] for label in y])

    xgb_full = XGBClassifier(
        n_estimators=180,
        learning_rate=0.025,
        max_depth=2,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=42,
        eval_metric="mlogloss"
    )
    xgb_full.fit(X_full_sc, y, sample_weight=sw_full)

    bundle = {
        "model": xgb_full,
        "scaler": scaler_full,
        "val_logloss": val_logloss,
        "val_acc": val_acc,
        "n_samples": len(X)
    }
    joblib.dump(bundle, bundle_path)
    return bundle

def ejecutar_modelo_y_generar_reporte(league_code, dias_a_futuro=7):
    if not API_KEY or API_KEY == "TU_FOOTBALL_API_KEY_AQUI":
        return "❌ Configura tu `FOOTBALL_API_KEY` antes de consultar."

    df = get_historical_data_cached(league_code)
    if df.empty or "home" not in df.columns:
        return f"❌ No se pudieron extraer datos históricos para *{league_code}*."

    X, y = prepare_training_dataset(df, min_hist=30, window=6)
    if len(X) < 40:
        return f"⚠️ No hay suficientes partidos procesables para *{league_code}*."

    bundle = entrenar_o_cargar_modelo(league_code, X, y)
    xgb = bundle["model"]
    scaler = bundle["scaler"]

    url = f"{BASE_URL}/competitions/{league_code}/matches?status=SCHEDULED,IN_PLAY,PAUSED"
    data_json, status = fetch_json_con_reintentos(url)
    if status != 200 or not data_json:
        return f"⚠️ Error consultando próximos partidos ({status})."

    proximos = data_json.get("matches", [])
    if not proximos:
        nombre_liga = LIGAS_DISPONIBLES.get(league_code, league_code)
        return f"⚠️ No hay encuentros programados para *{nombre_liga}*."

    ahora = datetime.now(timezone.utc)
    limite_fecha = ahora + timedelta(days=dias_a_futuro)

    partidos_filtrados = [
        m for m in proximos
        if m.get("status") in ["IN_PLAY", "PAUSED"]
        or (ahora <= datetime.fromisoformat(m["utcDate"].replace("Z", "+00:00")) <= limite_fecha)
    ]

    if not partidos_filtrados:
        proximos = sorted(proximos, key=lambda x: x["utcDate"])[:10]
    else:
        proximos = sorted(partidos_filtrados, key=lambda x: x["utcDate"])

    nombre_liga = LIGAS_DISPONIBLES.get(league_code, league_code)
    reporte = f"📊 *REPORTE ANALÍTICO v2: {nombre_liga}*\n"
    reporte += f"🧪 *Validación Out-of-Sample:* Acc {bundle['val_acc']:.1%} | LogLoss {bundle['val_logloss']:.3f} ({bundle['n_samples']} partidos)\n"
    reporte += "═" * 30 + "\n\n"

    mean_h_g = max(0.5, float(df["h_g"].mean()))
    mean_a_g = max(0.5, float(df["a_g"].mean()))

    for m in proximos:
        h_name, a_name = m["homeTeam"]["name"], m["awayTeam"]["name"]
        fecha = m["utcDate"][:10]
        jornada = m.get("matchday", "N/A")
        estado_str = "🔴 EN VIVO" if m.get("status") in ["IN_PLAY", "PAUSED"] else f"📅 JORNADA {jornada}"

        vec, avg_h_xg, avg_a_xg = construir_vector_partido(df, h_name, a_name, window=6)
        vec_sc = scaler.transform(vec.reshape(1, -1))
        prob_ia = xgb.predict_proba(vec_sc)[0]

        p_h_stat, p_e_stat, p_v_stat = calcular_probabilidades_poisson(avg_h_xg, avg_a_xg)

        p_h = 0.5 * prob_ia[0] + 0.5 * p_h_stat
        p_e = 0.5 * prob_ia[1] + 0.5 * p_e_stat
        p_v = 0.5 * prob_ia[2] + 0.5 * p_v_stat

        total_p = p_h + p_e + p_v
        p_h, p_e, p_v = p_h / total_p, p_e / total_p, p_v / total_p

        total_xg = avg_h_xg + avg_a_xg
        p_btts = (1 - poisson.pmf(0, avg_h_xg)) * (1 - poisson.pmf(0, avg_a_xg)) * 100
        p_over25 = (1 - sum(poisson.pmf(i, total_xg) for i in range(3))) * 100
        p_under25 = 100 - p_over25

        sugerencia = ""
        if p_h >= 0.55:
            sugerencia = f"💡 *SUGERENCIA:* Victoria {h_name} ({p_h:.1%})"
        elif p_v >= 0.55:
            sugerencia = f"💡 *SUGERENCIA:* Victoria {a_name} ({p_v:.1%})"
        elif p_h + p_e >= 0.74:
            sugerencia = f"💡 *SUGERENCIA:* Doble oportunidad 1X ({p_h + p_e:.1%})"
        elif p_v + p_e >= 0.74:
            sugerencia = f"💡 *SUGERENCIA:* Doble oportunidad X2 ({p_v + p_e:.1%})"
        elif p_over25 >= 65.0:
            sugerencia = f"💡 *SUGERENCIA:* Over 2.5 goles ({p_over25:.1f}%)"
        elif p_under25 >= 65.0:
            sugerencia = f"💡 *SUGERENCIA:* Under 2.5 goles ({p_under25:.1f}%)"

        c_h_favor, c_h_contra = get_team_corners_history_estimated(df, h_name, mean_h_g)
        c_a_favor, c_a_contra = get_team_corners_history_estimated(df, a_name, mean_a_g)

        exp_c_home = (c_h_favor + c_a_contra) / 2
        exp_c_away = (c_a_favor + c_h_contra) / 2
        total_exp_corners = exp_c_home + exp_c_away
        probs_corners = calcular_probabilidades_corners(total_exp_corners)

        mc = simular_partido_monte_carlo(avg_h_xg, avg_a_xg, total_exp_corners, n_simulaciones=10000)

        reporte += f"{estado_str} | 📅 {fecha}\n"
        reporte += f"⚽ *{h_name} vs {a_name}*\n"
        reporte += f"🏆 *Probabilidades (1X2):* Local: {p_h:.1%} | Empate: {p_e:.1%} | Visita: {p_v:.1%}\n\n"

        reporte += f"🎲 *SIMULACIÓN MONTE CARLO (10,000 partidos):*\n"
        reporte += f"    • *Marcador Top:* {mc['marcador_top']} ({mc['prob_marcador_top']:.1f}%)\n"
        reporte += f"    • *Alternativos:* {mc['marcador_alt1']} ({mc['prob_alt1']:.1f}%) | {mc['marcador_alt2']} ({mc['prob_alt2']:.1f}%)\n"
        reporte += f"    • *Rango de Goles:* {mc['rango_goles_txt']} ({mc['prob_rango_goles']:.1f}% de prob.)\n\n"

        reporte += f"🥅 Goles Est.: {h_name}: {avg_h_xg:.2f} | {a_name}: {avg_a_xg:.2f}\n"
        reporte += f"🔥 Ambos Anotan: {p_btts:.1f}% | Over 2.5: {p_over25:.1f}% | Under 2.5: {p_under25:.1f}%\n\n"

        if sugerencia:
            reporte += f"{sugerencia}\n\n"

        reporte += f"🏁 *PROYECCIÓN DE CÓRNERS:*\n"
        reporte += f"    • *Estimados:* {h_name}: {exp_c_home:.1f} | {a_name}: {exp_c_away:.1f} (Total: {total_exp_corners:.1f})\n"
        reporte += f"    • *Volatilidad:* {mc['lim_inf_c']} a {mc['lim_sup_c']} córners ({mc['prob_rango_c']:.1f}%)\n"
        reporte += f"    • +7.5: {probs_corners['+7.5']:.1f}% | +8.5: {probs_corners['+8.5']:.1f}% | +9.5: {probs_corners['+9.5']:.1f}%\n"
        reporte += "─────────────────────────────\n"

    return reporte

# ==========================================
# HANDLERS DEL BOT DE TELEGRAM
# ==========================================
def obtener_menu_ligas():
    menu = "⚽ *LIGAS DISPONIBLES EN EL BOT*\n\n"
    menu += "Envía el código de la liga para generar el análisis:\n\n"
    for codigo, nombre in LIGAS_DISPONIBLES.items():
        menu += f"• *{codigo}* ➔ {nombre}\n"
    menu += "\nComandos extra: `/status` (ver estado de caché y disco)"
    return menu

@bot.message_handler(commands=["start", "help"])
def enviar_bienvenida(message):
    bienvenida = (
        "🤖 *Bot de Predicción Predictiva de Fútbol v2*\n"
        "Modelo XGBoost Regularizado + Poisson Contextual + Monte Carlo.\n\n"
    )
    bot.reply_to(message, bienvenida + obtener_menu_ligas(), parse_mode="Markdown")

@bot.message_handler(commands=["status"])
def ver_estado_cache(message):
    archivos = sorted(os.listdir(DATA_DIR)) if os.path.exists(DATA_DIR) else []
    csvs = [f for f in archivos if f.endswith(".csv")]
    modelos = [f for f in archivos if f.endswith(".pkl")]
    msg = (
        f"💾 *Estado del Almacenamiento*\n"
        f"• Ruta activa (`DATA_DIR`): `{DATA_DIR}`\n"
        f"• Archivos CSV cacheados: `{len(csvs)}`\n"
        f"• Modelos entrenados: `{len(modelos)}`\n"
    )
    bot.reply_to(message, msg, parse_mode="Markdown")

@bot.message_handler(func=lambda msg: True)
def responder_prompt(message):
    texto = message.text.strip().upper()

    if texto in LIGAS_DISPONIBLES:
        nombre_liga = LIGAS_DISPONIBLES[texto]
        bot.reply_to(message, f"⏳ Procesando datos y ejecutando modelo v2 para *{nombre_liga}* ({texto})...", parse_mode="Markdown")
        try:
            resultado = ejecutar_modelo_y_generar_reporte(texto, dias_a_futuro=7)
            enviar_mensaje_largo(message.chat.id, resultado)
        except Exception as e:
            bot.reply_to(message, f"❌ Ocurrió un error al procesar la solicitud: {e}")
    else:
        bot.reply_to(message, f"⚠️ Código de liga no reconocido.\n\n" + obtener_menu_ligas(), parse_mode="Markdown")

if __name__ == "__main__":
    Thread(target=run_flask).start()
    print("🤖 Bot de Telegram activo y esperando comandos...")
    bot.infinity_polling(timeout=10, long_polling_timeout=5)
