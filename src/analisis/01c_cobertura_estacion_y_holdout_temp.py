"""
01c_cobertura_estacion_y_holdout_temp.py
1) Desglose por estación de la cobertura SPEI-6 según criterio mensual de lluvia (C01+C02).
2) Validación hold-out de las 3 capas de imputación térmica y prueba de corrección de sesgo (C03).
"""

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "crudo"
TABLAS_DIR = BASE_DIR / "output" / "tablas"
TABLAS_DIR.mkdir(parents=True, exist_ok=True)

CODIGOS_ESTACION = {
    86068: "MCAL", 86086: "PTOC", 86097: "PJC", 86128: "PCOL",
    86134: "CONC", 86170: "GBRU", 86185: "SPED", 86192: "SEST",
    86210: "SGUA", 86218: "LUQUE", 86221: "PARA", 86233: "VILL",
    86234: "COVIE", 86246: "MINGA", 86255: "PILAR", 86260: "SJBA",
    86268: "CAAZ", 86285: "CMEZA", 86297: "ENCAR",
}


def haversine_matrix(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    lat_rad, lon_rad = np.radians(lats), np.radians(lons)
    dlat = lat_rad[:, None] - lat_rad
    dlon = lon_rad[:, None] - lon_rad
    a = np.sin(dlat / 2) ** 2 + np.cos(lat_rad[:, None]) * np.cos(lat_rad) * np.sin(dlon / 2) ** 2
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(a))


def metricas(y_pred: np.ndarray, y_true: np.ndarray) -> dict:
    err = y_pred - y_true
    return {
        "n_eval": int(len(err)),
        "sesgo": float(np.mean(err)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
    }


def main() -> None:
    raw = pd.read_csv(RAW_DIR / "db_climapy.csv")
    meta = pd.read_csv(RAW_DIR / "estaciones_paraguay.csv")
    raw["estacion_id"] = raw["Código"].replace(CODIGOS_ESTACION)
    raw["fecha"] = pd.to_datetime(raw["Date"], errors="coerce")

    df = raw[(raw["estacion_id"] != "PARA") & (raw["fecha"].notna())].copy()
    df = df.rename(columns={
        "rain_mm": "lluvia", "tmed_C": "temp_med",
        "tmin_C": "temp_min", "tmax_C": "temp_max"
    })

    rango = pd.date_range("2000-01-01", "2023-12-31", freq="D")
    estaciones = sorted(df["estacion_id"].unique())
    idx = pd.MultiIndex.from_product([estaciones, rango], names=["estacion_id", "fecha"])
    panel = (
        df.drop_duplicates(subset=["estacion_id", "fecha"])
        .set_index(["estacion_id", "fecha"])
        .reindex(idx)
        .reset_index()
        .sort_values(["estacion_id", "fecha"])
        .reset_index(drop=True)
    )

    # =========================================================================
    # PARTE 1: COBERTURA SPEI-6 POR ESTACIÓN SEGÚN CRITERIO DE LLUVIA (C01+C02)
    # =========================================================================
    panel["fecha_mes"] = panel["fecha"].dt.to_period("M").dt.to_timestamp()
    panel["dias_mes"] = panel["fecha"].dt.days_in_month
    m = (
        panel.groupby(["estacion_id", "fecha_mes"])
        .agg(dias_mes=("dias_mes", "first"), validos=("lluvia", "count"))
        .reset_index()
        .sort_values(["estacion_id", "fecha_mes"])
    )
    m["faltantes"] = m["dias_mes"] - m["validos"]

    tabla_cob = pd.DataFrame({"estacion_id": estaciones})
    for col_name, cond in [
        ("mes_100pct", m["faltantes"] == 0),
        ("mes_le1d", m["faltantes"] <= 1),
        ("mes_ge25d", m["validos"] >= 25),
    ]:
        m["_ok"] = cond.astype(int)
        spei_ok = m.groupby("estacion_id")["_ok"].transform(lambda s: s.rolling(6, min_periods=6).sum() == 6)
        res = (
            m.assign(_spei=spei_ok.astype(int))
            .groupby("estacion_id")
            .agg(meses_ok=("_ok", "sum"), spei6_ok=("_spei", "sum"))
            .reset_index()
        )
        res[f"pct_spei6_{col_name}"] = (res["spei6_ok"] / 283.0) * 100
        tabla_cob = tabla_cob.merge(
            res.rename(columns={"meses_ok": f"n_{col_name}", "spei6_ok": f"spei6_{col_name}"}),
            on="estacion_id",
        )

    print("=== PART 1: COBERTURA SPEI-6 POR ESTACIÓN (sobre 283 ventanas posibles jun-2000..dic-2023) ===")
    print(tabla_cob.sort_values("spei6_mes_100pct").to_string(index=False, float_format=lambda x: f"{x:5.1f}"))
    tabla_cob.to_csv(TABLAS_DIR / "cobertura_spei6_por_estacion_criterios.csv", index=False)

    # =========================================================================
    # PARTE 2: VALIDACIÓN HOLD-OUT DE IMPUTACIÓN TÉRMICA (C03)
    # =========================================================================
    # Para evaluación limpia: descartar temporalmente del set de prueba los días con anomalía térmica severa
    qc_malo = (
        (panel["temp_min"] > panel["temp_max"])
        | ((panel["temp_med"] - panel["temp_max"]) > 1.0)
        | ((panel["temp_min"] - panel["temp_med"]) > 4.0)
    )
    tmed_clean = panel["temp_med"].where(~qc_malo, np.nan)
    panel["tmed_clean"] = tmed_clean
    panel["mes"] = panel["fecha"].dt.month

    rng = np.random.default_rng(42)
    resultados_val = []

    # --- 2A. Validación Capa 1 (5-fold CV por años para no tener fuga de sesgo) ---
    c1_df = panel.dropna(subset=["tmed_clean", "temp_min", "temp_max"]).copy()
    c1_df["tmed_prom"] = (c1_df["temp_min"] + c1_df["temp_max"]) / 2.0
    c1_df["anio"] = c1_df["fecha"].dt.year
    # Ajuste fuera de muestra dejando fuera bloques de 4 años
    c1_df["fold"] = (c1_df["anio"] - 2000) // 4
    c1_df["tmed_c1_corregida"] = np.nan
    for f in sorted(c1_df["fold"].unique()):
        train = c1_df[c1_df["fold"] != f]
        test_idx = c1_df["fold"] == f
        sesgo_em = (
            train.assign(diff=train["tmed_prom"] - train["tmed_clean"])
            .groupby(["estacion_id", "mes"])["diff"]
            .mean()
        )
        bias_map = c1_df.loc[test_idx, ["estacion_id", "mes"]].merge(
            sesgo_em.reset_index(), on=["estacion_id", "mes"], how="left"
        )["diff"].values
        c1_df.loc[test_idx, "tmed_c1_corregida"] = c1_df.loc[test_idx, "tmed_prom"].values - bias_map

    m_c1_raw = metricas(c1_df["tmed_prom"].values, c1_df["tmed_clean"].values)
    m_c1_corr = metricas(c1_df["tmed_c1_corregida"].values, c1_df["tmed_clean"].values)
    resultados_val.append({"metodo": "Capa 1: (Tmin+Tmax)/2 directo", **m_c1_raw})
    resultados_val.append({"metodo": "Capa 1: (Tmin+Tmax)/2 sin sesgo (estacion-mes, CV)", **m_c1_corr})

    # --- 2B. Validación Capa 2 (enmascarando bloques conocidos de 1, 2 y 3 días) ---
    # Seleccionamos posiciones donde [t-1 .. t+k] son todos observados limpios
    for k in [1, 2, 3]:
        preds, trues = [], []
        for est, g in panel.groupby("estacion_id"):
            vals = g["tmed_clean"].values
            valid_win = np.ones(len(vals), dtype=bool)
            for offset in range(-1, k + 1):
                shifted = np.roll(np.isfinite(vals), -offset)
                valid_win &= shifted
            valid_win[:2] = False
            valid_win[-(k + 2):] = False
            candidatos = np.where(valid_win)[0]
            # Tomar hasta 60 bloques no solapados por estación
            rng.shuffle(candidatos)
            usados = np.zeros(len(vals), dtype=bool)
            elegidos = []
            for pos in candidatos:
                if not usados[pos - 1 : pos + k + 1].any():
                    elegidos.append(pos)
                    usados[pos - 1 : pos + k + 1] = True
                if len(elegidos) >= 60:
                    break
            for pos in elegidos:
                y0, y1 = vals[pos - 1], vals[pos + k]
                for step in range(k):
                    pred = y0 + (y1 - y0) * ((step + 1) / (k + 1))
                    preds.append(pred)
                    trues.append(vals[pos + step])
        m_c2 = metricas(np.array(preds), np.array(trues))
        resultados_val.append({"metodo": f"Capa 2: Interpolacion lineal (gap={k}d)", **m_c2})

    # --- 2C. Validación Capa 3 (bloques de 7 días vs vecina más cercana, directa vs sesgo-ajustada) ---
    meta_18 = meta[meta["Estación"] != "PARA"].copy().reset_index(drop=True)
    dist_mat = haversine_matrix(meta_18["latitud"].values, meta_18["longitud"].values)
    np.fill_diagonal(dist_mat, np.inf)
    vecino_idx = np.argmin(dist_mat, axis=1)
    mapa_vec = dict(zip(meta_18["Estación"].values, meta_18["Estación"].values[vecino_idx]))
    mapa_dist = dict(zip(meta_18["Estación"].values, np.min(dist_mat, axis=1)))

    wide = panel.pivot(index="fecha", columns="estacion_id", values="tmed_clean")
    meses_idx = wide.index.month

    por_est_c3 = []
    all_raw_p, all_corr_p, all_t = [], [], []
    k_block = 7
    for est in estaciones:
        vec = mapa_vec[est]
        s_est = wide[est].values
        s_vec = wide[vec].values
        valid_pair = np.isfinite(s_est) & np.isfinite(s_vec)
        # Ventanas de 7 días consecutivos válidos en ambas estaciones (donante 100% observado)
        win_ok = np.convolve(valid_pair.astype(int), np.ones(k_block, dtype=int), mode="valid") == k_block
        cand = np.where(win_ok)[0]
        rng.shuffle(cand)
        usados = np.zeros(len(s_est), dtype=bool)
        bloques = []
        for pos in cand:
            if not usados[pos : pos + k_block].any():
                bloques.append(pos)
                usados[pos : pos + k_block] = True
            if len(bloques) >= 30:  # 30 bloques de 7 días = 210 días por estación
                break

        # Calcular diferencia media mensual excluyendo los bloques enmascarados
        mask_train = valid_pair.copy()
        for pos in bloques:
            mask_train[pos : pos + k_block] = False
        diff_mes = {}
        for m_num in range(1, 13):
            sel = mask_train & (meses_idx == m_num)
            diff_mes[m_num] = np.mean(s_est[sel] - s_vec[sel]) if sel.any() else 0.0

        est_raw, est_corr, est_true = [], [], []
        for pos in bloques:
            for d in range(k_block):
                idx_d = pos + d
                m_d = meses_idx[idx_d]
                est_raw.append(s_vec[idx_d])
                est_corr.append(s_vec[idx_d] + diff_mes[m_d])
                est_true.append(s_est[idx_d])

        m_raw = metricas(np.array(est_raw), np.array(est_true))
        m_cor = metricas(np.array(est_corr), np.array(est_true))
        por_est_c3.append({
            "estacion_id": est, "vecina": vec, "dist_km": mapa_dist[est],
            "sesgo_directo": m_raw["sesgo"], "rmse_directo": m_raw["rmse"],
            "sesgo_ajustado": m_cor["sesgo"], "rmse_ajustado": m_cor["rmse"],
        })
        all_raw_p.extend(est_raw)
        all_corr_p.extend(est_corr)
        all_t.extend(est_true)

    resultados_val.append({"metodo": "Capa 3: Vecina directa (bloques 7d, donante obs.)", **metricas(np.array(all_raw_p), np.array(all_t))})
    resultados_val.append({"metodo": "Capa 3: Vecina + sesgo mensual (bloques 7d, donante obs.)", **metricas(np.array(all_corr_p), np.array(all_t))})

    val_resumen = pd.DataFrame(resultados_val)
    c3_detalle = pd.DataFrame(por_est_c3).sort_values("dist_km", ascending=False)

    print("\n=== PART 2: VALIDACIÓN HOLD-OUT DE IMPUTACIÓN TÉRMICA (C03) ===")
    print(val_resumen.to_string(index=False, float_format=lambda x: f"{x:6.3f}"))
    print("\n=== PART 3: CAPA 3 POR ESTACIÓN (DIRECTA VS AJUSTE DE SESGO MENSUAL) ===")
    print(c3_detalle.to_string(index=False, float_format=lambda x: f"{x:6.3f}"))

    val_resumen.to_csv(TABLAS_DIR / "validacion_imputacion_temp_resumen_c03.csv", index=False)
    c3_detalle.to_csv(TABLAS_DIR / "validacion_imputacion_capa3_por_estacion_c03.csv", index=False)


if __name__ == "__main__":
    main()