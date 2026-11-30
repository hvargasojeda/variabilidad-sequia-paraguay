"""
02_construir_panel_limpio.py
Pipeline definitivo de la Etapa 1 (C01, C02, C03, C04):
  - Control de calidad físico + detección espacial de errores térmicos aislados
  - Imputación térmica validada sin sesgo y con banderas de origen (0,1,2,3,9)
  - Tratamiento de precipitación: preservación estricta + estimación espacial validada
    exclusivamente en brechas cortas (1-3 días) con banderas
  - Agregación mensual diferenciada (OMM >=25d para Tmed; 100% días cubiertos para lluvia)
"""

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "crudo"
PROC_DIR = BASE_DIR / "data" / "procesado"
TABLAS_DIR = BASE_DIR / "output" / "tablas"
PROC_DIR.mkdir(parents=True, exist_ok=True)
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


def calcular_longitudes_gaps(serie: pd.Series, estaciones: pd.Series) -> pd.Series:
    is_na = serie.isna()
    cambio = (estaciones != estaciones.shift()) | (is_na != is_na.shift())
    bloques = cambio.cumsum()
    sizes = serie[is_na].groupby(bloques).transform("size")
    return sizes.reindex(serie.index).fillna(0).astype(int)


def main() -> None:
    print("=" * 72)
    print("CONSTRUCCIÓN DEL PANEL LIMPIO Y TRAZABLE (ETAPA 1 FINAL)")
    print("=" * 72)

    raw = pd.read_csv(RAW_DIR / "db_climapy.csv")
    meta = pd.read_csv(RAW_DIR / "estaciones_paraguay.csv")
    meta_18 = meta[meta["Estación"] != "PARA"].copy().rename(columns={"Estación": "estacion_id"}).reset_index(drop=True)

    raw["estacion_id"] = raw["Código"].replace(CODIGOS_ESTACION)
    raw["fecha"] = pd.to_datetime(raw["Date"], errors="coerce")

    # 1. Filtrar fechas nulas de relleno calendario y estación truncada PARA
    df = raw[(raw["estacion_id"] != "PARA") & (raw["fecha"].notna())].copy()
    df = df.rename(columns={
        "rain_mm": "lluvia",
        "tmed_C": "temp_med",
        "tmin_C": "temp_min",
        "tmax_C": "temp_max",
    })

    rango = pd.date_range("2000-01-01", "2023-12-31", freq="D")
    estaciones = sorted(df["estacion_id"].unique())
    idx = pd.MultiIndex.from_product([estaciones, rango], names=["estacion_id", "fecha"])
    panel = (
        df[["estacion_id", "fecha", "lluvia", "temp_med", "temp_min", "temp_max"]]
        .drop_duplicates(subset=["estacion_id", "fecha"])
        .set_index(["estacion_id", "fecha"])
        .reindex(idx)
        .reset_index()
        .sort_values(["estacion_id", "fecha"])
        .reset_index(drop=True)
    )
    panel["mes"] = panel["fecha"].dt.month

    # -------------------------------------------------------------------------
    # 2. CONTROL DE CALIDAD FÍSICO Y ESPACIAL (C04)
    # -------------------------------------------------------------------------
    qc_tmin_gt_tmax = panel["temp_min"] > panel["temp_max"]
    qc_tmed_gt_tmax = (panel["temp_med"] - panel["temp_max"]) > 1.0

    # Para tmin - tmed > 4.0: distinguir frente frío sincrónico (>=2 estaciones en la fecha) vs error aislado
    cand_caida = (panel["temp_min"] - panel["temp_med"]) > 4.0
    conteo_fecha = cand_caida.groupby(panel["fecha"]).transform("sum")
    qc_caida_aislada = cand_caida & (conteo_fecha == 1)

    qc_rain_inval = (panel["lluvia"] < 0) | (panel["lluvia"] > 300)

    n_qc_extremos = int(qc_tmin_gt_tmax.sum())
    n_qc_tmed_tmax = int(qc_tmed_gt_tmax.sum())
    n_qc_caida_aislada = int(qc_caida_aislada.sum())
    n_qc_frente_preservado = int((cand_caida & (conteo_fecha >= 2)).sum())

    # Aplicar anulaciones QC sin tocar columnas de respaldo si no corresponde
    panel["temp_min_qc"] = panel["temp_min"].where(~qc_tmin_gt_tmax, np.nan)
    panel["temp_max_qc"] = panel["temp_max"].where(~qc_tmin_gt_tmax, np.nan)
    qc_tmed_malo = qc_tmed_gt_tmax | qc_caida_aislada
    panel["temp_med_obs"] = panel["temp_med"].where(~qc_tmed_malo, np.nan)
    panel["lluvia_obs"] = panel["lluvia"].where(~qc_rain_inval, np.nan)

    print("\n[1] Control de Calidad diario (QC):")
    print(f"    - Registros con tmin > tmax anulados (tmin, tmax -> NaN): {n_qc_extremos}")
    print(f"    - Registros con tmed > tmax + 1.0 C anulados (tmed -> NaN): {n_qc_tmed_tmax}")
    print(f"    - Caídas tmin - tmed > 4.0 C aisladas anuladas (error):   {n_qc_caida_aislada}")
    print(f"    - Caídas tmin - tmed > 4.0 C sincrónicas PRESERVADAS:     {n_qc_frente_preservado}")
    print(f"    - Lluvia fuera de rango [0, 300] mm/d anulada:            {int(qc_rain_inval.sum())}")

    # -------------------------------------------------------------------------
    # 3. IMPUTACIÓN TÉRMICA VALIDADA CON BANDERAS (C03)
    # -------------------------------------------------------------------------
    # Vecinos ordenados por distancia
    dist_mat = haversine_matrix(meta_18["latitud"].values, meta_18["longitud"].values)
    np.fill_diagonal(dist_mat, np.inf)
    est_meta = meta_18["estacion_id"].values
    vecinos_ordenados = {}
    for i, est in enumerate(est_meta):
        orden = np.argsort(dist_mat[i])
        vecinos_ordenados[est] = [(est_meta[j], float(dist_mat[i, j])) for j in orden if est_meta[j] != est]

    panel["temp_med_imp"] = panel["temp_med_obs"].copy()
    panel["flag_tmed"] = np.where(panel["temp_med_obs"].notna(), 0, 9)

    # Capa 1: (Tmin + Tmax)/2 menos sesgo estación-mes calculado sobre datos limpios
    valid_c1 = panel.dropna(subset=["temp_med_obs", "temp_min_qc", "temp_max_qc"]).copy()
    valid_c1["diff"] = ((valid_c1["temp_min_qc"] + valid_c1["temp_max_qc"]) / 2.0) - valid_c1["temp_med_obs"]
    sesgo_c1 = valid_c1.groupby(["estacion_id", "mes"])["diff"].mean().rename("sesgo_c1")
    panel = panel.merge(sesgo_c1, on=["estacion_id", "mes"], how="left")

    mask_c1 = (
        panel["temp_med_imp"].isna()
        & panel["temp_min_qc"].notna()
        & panel["temp_max_qc"].notna()
    )
    panel.loc[mask_c1, "temp_med_imp"] = (
        (panel.loc[mask_c1, "temp_min_qc"] + panel.loc[mask_c1, "temp_max_qc"]) / 2.0
        - panel.loc[mask_c1, "sesgo_c1"]
    )
    panel.loc[mask_c1, "flag_tmed"] = 1

    # Capa 2: Transferencia espacial desde vecina estrictamente OBSERVADA (flag=0) + ajuste de sesgo mensual
    # (Se prueba 1ra vecina, luego 2da, luego 3ra si hiciera falta)
    wide_tmed_obs = panel.pivot(index="fecha", columns="estacion_id", values="temp_med_obs")
    meses_idx = wide_tmed_obs.index.month

    for k_vec in range(3):  # hasta 3ra vecina más cercana
        faltan = panel["temp_med_imp"].isna()
        if not faltan.any():
            break
        for est in estaciones:
            vec, dist_km = vecinos_ordenados[est][k_vec]
            s_est = wide_tmed_obs[est]
            s_vec = wide_tmed_obs[vec]
            # Diferencia media mensual en días comunes observados
            diff_mes = {}
            for m_num in range(1, 13):
                sel = (meses_idx == m_num) & s_est.notna() & s_vec.notna()
                diff_mes[m_num] = float((s_est[sel] - s_vec[sel]).mean()) if sel.any() else 0.0

            mask_est = (panel["estacion_id"] == est) & panel["temp_med_imp"].isna()
            if not mask_est.any():
                continue
            fechas_miss = panel.loc[mask_est, "fecha"]
            vals_vec = s_vec.reindex(fechas_miss).values
            ajustes = np.array([diff_mes[d.month] for d in fechas_miss])
            valid_don = np.isfinite(vals_vec)
            idx_fill = panel.index[mask_est][valid_don]
            panel.loc[idx_fill, "temp_med_imp"] = vals_vec[valid_don] + ajustes[valid_don]
            panel.loc[idx_fill, "flag_tmed"] = 2

    # Capa 3: Interpolación lineal solo si persistiera un hueco corto <= 3 días sin donante observado
    panel = panel.sort_values(["estacion_id", "fecha"]).reset_index(drop=True)
    gap_tmed = calcular_longitudes_gaps(panel["temp_med_imp"], panel["estacion_id"])
    interp_tmed = panel.groupby("estacion_id")["temp_med_imp"].transform(lambda s: s.interpolate(method="linear"))
    mask_c3 = panel["temp_med_imp"].isna() & (gap_tmed > 0) & (gap_tmed <= 3)
    panel.loc[mask_c3, "temp_med_imp"] = interp_tmed.loc[mask_c3]
    panel.loc[mask_c3, "flag_tmed"] = 3

    print("\n[2] Resumen de Banderas de Temperatura Media (flag_tmed sobre 157,788 días):")
    print(panel["flag_tmed"].value_counts().sort_index().to_string())

    # -------------------------------------------------------------------------
    # 4. PRECIPITACIÓN: PRESERVACIÓN ESTRICTA + RESCATE CORTO 1-3 DÍAS (C01)
    # -------------------------------------------------------------------------
    panel["lluvia_corta"] = panel["lluvia_obs"].copy()
    panel["flag_lluvia"] = np.where(panel["lluvia_obs"].notna(), 0, 9)

    gap_rain = calcular_longitudes_gaps(panel["lluvia_obs"], panel["estacion_id"])
    wide_rain_obs = panel.pivot(index="fecha", columns="estacion_id", values="lluvia_obs")

    for k_vec in range(3):
        mask_short = panel["lluvia_corta"].isna() & (gap_rain > 0) & (gap_rain <= 3)
        if not mask_short.any():
            break
        for est in estaciones:
            vec, _ = vecinos_ordenados[est][k_vec]
            s_est = wide_rain_obs[est]
            s_vec = wide_rain_obs[vec]
            ratio_mes = {}
            for m_num in range(1, 13):
                sel = (meses_idx == m_num) & s_est.notna() & s_vec.notna()
                mv = s_vec[sel].mean()
                ratio_mes[m_num] = float(s_est[sel].mean() / mv) if (sel.any() and mv > 0) else 1.0

            mask_est = (panel["estacion_id"] == est) & panel["lluvia_corta"].isna() & (gap_rain > 0) & (gap_rain <= 3)
            if not mask_est.any():
                continue
            fechas_miss = panel.loc[mask_est, "fecha"]
            vals_vec = s_vec.reindex(fechas_miss).values
            ratios = np.array([ratio_mes[d.month] for d in fechas_miss])
            valid_don = np.isfinite(vals_vec)
            idx_fill = panel.index[mask_est][valid_don]
            panel.loc[idx_fill, "lluvia_corta"] = vals_vec[valid_don] * ratios[valid_don]
            panel.loc[idx_fill, "flag_lluvia"] = 1

    print("\n[3] Resumen de Banderas de Lluvia (flag_lluvia sobre 157,788 días):")
    print(panel["flag_lluvia"].value_counts().sort_index().to_string())

    # Guardar panel diario limpio con banderas
    cols_diario = [
        "estacion_id", "fecha",
        "lluvia_obs", "lluvia_corta", "flag_lluvia",
        "temp_med_obs", "temp_med_imp", "flag_tmed",
        "temp_min_qc", "temp_max_qc",
    ]
    panel[cols_diario].to_csv(PROC_DIR / "panel_diario_limpio.csv", index=False)

    # -------------------------------------------------------------------------
    # 5. AGREGACIÓN MENSUAL DIFERENCIADA (C01 + C02)
    # -------------------------------------------------------------------------
    panel["fecha_mes"] = panel["fecha"].dt.to_period("M").dt.to_timestamp()
    panel["dias_mes"] = panel["fecha"].dt.days_in_month

    g = panel.groupby(["estacion_id", "fecha_mes"])
    mensual = pd.DataFrame({
        "dias_mes": g["dias_mes"].first(),
        "n_tmed_obs": g["flag_tmed"].apply(lambda s: int((s == 0).sum())),
        "n_tmed_imp": g["flag_tmed"].apply(lambda s: int(s.isin([1, 2, 3]).sum())),
        "n_tmed_val": g["temp_med_imp"].count(),
        "temp_media_raw": g["temp_med_imp"].mean(),
        "n_lluvia_obs": g["lluvia_obs"].count(),
        "n_lluvia_corta_val": g["lluvia_corta"].count(),
        "n_lluvia_imp": g["flag_lluvia"].apply(lambda s: int((s == 1).sum())),
        "suma_lluvia_obs": g["lluvia_obs"].sum(),
        "suma_lluvia_corta": g["lluvia_corta"].sum(),
    }).reset_index().rename(columns={"fecha_mes": "fecha"})

    # Regla OMM para temperatura media: >= 25 días válidos
    mensual["temp_media"] = mensual["temp_media_raw"].where(mensual["n_tmed_val"] >= 25, np.nan)

    # Reglas de precipitación total (C01):
    # - estricta: 100% días observados (0 días imputados)
    # - validada: 100% días cubiertos (solo rescate espacial validado en brechas 1-3d)
    # - orig25: regla previa >=25d (solo para comparación metodológica)
    mensual["lluvia_total_estricta"] = mensual["suma_lluvia_obs"].where(
        mensual["n_lluvia_obs"] == mensual["dias_mes"], np.nan
    )
    mensual["lluvia_total_validada"] = mensual["suma_lluvia_corta"].where(
        mensual["n_lluvia_corta_val"] == mensual["dias_mes"], np.nan
    )
    mensual["lluvia_total_orig25"] = mensual["suma_lluvia_obs"].where(
        mensual["n_lluvia_obs"] >= 25, np.nan
    )

    mensual = mensual.drop(columns=["temp_media_raw", "suma_lluvia_obs", "suma_lluvia_corta"])
    mensual = mensual.sort_values(["estacion_id", "fecha"]).reset_index(drop=True)

    mensual.to_csv(PROC_DIR / "datos_mensuales_limpios.csv", index=False)
    meta_18.to_csv(PROC_DIR / "metadata_estaciones_finales.csv", index=False)

    # Tabla resumen de cobertura mensual por estación (C01 + C02)
    mensual["spei_ok_estricta"] = (
        mensual.assign(_ok=mensual["lluvia_total_estricta"].notna().astype(int))
        .groupby("estacion_id")["_ok"]
        .transform(lambda s: s.rolling(6, min_periods=6).sum() == 6)
    )
    mensual["spei_ok_validada"] = (
        mensual.assign(_ok=mensual["lluvia_total_validada"].notna().astype(int))
        .groupby("estacion_id")["_ok"]
        .transform(lambda s: s.rolling(6, min_periods=6).sum() == 6)
    )
    mensual["spei_ok_orig25"] = (
        mensual.assign(_ok=mensual["lluvia_total_orig25"].notna().astype(int))
        .groupby("estacion_id")["_ok"]
        .transform(lambda s: s.rolling(6, min_periods=6).sum() == 6)
    )

    resumen_est = (
        mensual.groupby("estacion_id")
        .agg(
            meses_tmed_ok=("temp_media", lambda s: int(s.notna().sum())),
            meses_rain_estricta=("lluvia_total_estricta", lambda s: int(s.notna().sum())),
            meses_rain_validada=("lluvia_total_validada", lambda s: int(s.notna().sum())),
            meses_rain_orig25=("lluvia_total_orig25", lambda s: int(s.notna().sum())),
            spei6_estricta=("spei_ok_estricta", "sum"),
            spei6_validada=("spei_ok_validada", "sum"),
            spei6_orig25=("spei_ok_orig25", "sum"),
        )
        .reset_index()
    )
    resumen_est.to_csv(TABLAS_DIR / "tabla_c01_c02_cobertura_mensual_estaciones.csv", index=False)

    print("\n[4] Cobertura mensual global (sobre 5,184 meses-estación) y SPEI-6 (sobre 5,094):")
    print(f"    - temp_media válida (>=25d):        {mensual['temp_media'].notna().sum()} / 5184")
    print(f"    - lluvia_total_estricta (100% obs): {mensual['lluvia_total_estricta'].notna().sum()} / 5184 -> SPEI-6: {int(mensual['spei_ok_estricta'].sum())} / 5094")
    print(f"    - lluvia_total_validada (1-3d rec): {mensual['lluvia_total_validada'].notna().sum()} / 5184 -> SPEI-6: {int(mensual['spei_ok_validada'].sum())} / 5094")
    print(f"    - lluvia_total_orig25 (>=25d):      {mensual['lluvia_total_orig25'].notna().sum()} / 5184 -> SPEI-6: {int(mensual['spei_ok_orig25'].sum())} / 5094")
    print("\nDetalle por estación:")
    print(resumen_est.to_string(index=False))
    print("\nArchivos generados en data/procesado/ y output/tablas/.")


if __name__ == "__main__":
    main()