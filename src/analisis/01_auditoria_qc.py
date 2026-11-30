"""
01_auditoria_qc.py
Auditoría de calidad, fechas nulas, cobertura real y sesgos previos a la imputación
para el panel climático de Paraguay (2000-2023).

Resuelve los diagnósticos requeridos por los comentarios C01, C03 y C04.
"""

from pathlib import Path
import numpy as np
import pandas as pd

# =============================================================================
# 1. RUTAS RELATIVAS DEL REPOSITORIO
# =============================================================================
BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "crudo"
TABLAS_DIR = BASE_DIR / "output" / "tablas"
TABLAS_DIR.mkdir(parents=True, exist_ok=True)

RUTA_CLIMA = RAW_DIR / "db_climapy.csv"
RUTA_META = RAW_DIR / "estaciones_paraguay.csv"

CODIGOS_ESTACION = {
    86068: "MCAL",
    86086: "PTOC",
    86097: "PJC",
    86128: "PCOL",
    86134: "CONC",
    86170: "GBRU",
    86185: "SPED",
    86192: "SEST",
    86210: "SGUA",
    86218: "LUQUE",
    86221: "PARA",
    86233: "VILL",
    86234: "COVIE",
    86246: "MINGA",
    86255: "PILAR",
    86260: "SJBA",
    86268: "CAAZ",
    86285: "CMEZA",
    86297: "ENCAR",
}


def haversine_matrix(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    lat_rad = np.radians(lats)
    lon_rad = np.radians(lons)
    dlat = lat_rad[:, None] - lat_rad
    dlon = lon_rad[:, None] - lon_rad
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat_rad[:, None]) * np.cos(lat_rad) * np.sin(dlon / 2.0) ** 2
    )
    return 6371.0 * 2.0 * np.arcsin(np.sqrt(a))


def main() -> None:
    print("=" * 72)
    print("AUDITORÍA DE DATOS CRUDOS Y CONTROL DE CALIDAD (ETAPA 1)")
    print("=" * 72)

    if not RUTA_CLIMA.exists():
        raise FileNotFoundError(f"No se encontró: {RUTA_CLIMA}")
    if not RUTA_META.exists():
        raise FileNotFoundError(f"No se encontró: {RUTA_META}")

    raw = pd.read_csv(RUTA_CLIMA)
    meta = pd.read_csv(RUTA_META)

    raw["estacion_id"] = raw["Código"].replace(CODIGOS_ESTACION)
    raw["fecha"] = pd.to_datetime(raw["Date"], errors="coerce")

    # -------------------------------------------------------------------------
    # A. AUDITORÍA DE LOS REGISTROS CON FECHA NULA (ej. los 3,021 NaN)
    # -------------------------------------------------------------------------
    nulos_fecha = raw[raw["fecha"].isna()].copy()
    print(f"\n[A] Registros con Date == NaN o no parseable: {len(nulos_fecha)}")
    cols_clima = ["rain_mm", "tmed_C", "tmin_C", "tmax_C", "hum_%", "pa_hpa"]
    cols_presentes = [c for c in cols_clima if c in nulos_fecha.columns]
    datos_validos_en_fecha_nula = nulos_fecha[cols_presentes].notna().sum()
    print("    Valores climáticos NO nulos dentro de filas con Date == NaN:")
    for col, cnt in datos_validos_en_fecha_nula.items():
        print(f"      - {col}: {cnt}")

    if len(nulos_fecha) > 0:
        cal_check = nulos_fecha[["Mes", "Día"]].drop_duplicates().sort_values(["Mes", "Día"])
        print("    Combinaciones (Mes, Día) únicas en Date == NaN (muestra):")
        print("   ", cal_check.to_dict(orient="records")[:12])

    # -------------------------------------------------------------------------
    # B. PANEL DE 18 ESTACIONES (SIN PARA), RANGO 2000-01-01 A 2023-12-31
    # -------------------------------------------------------------------------
    df_valid = raw[(raw["estacion_id"] != "PARA") & (raw["fecha"].notna())].copy()
    df_valid = df_valid.rename(
        columns={
            "rain_mm": "lluvia",
            "tmed_C": "temp_med",
            "tmin_C": "temp_min",
            "tmax_C": "temp_max",
            "hum_%": "humedad",
            "pa_hpa": "presion",
        }
    )

    duplicados = df_valid.duplicated(subset=["estacion_id", "fecha"]).sum()
    fuera_rango = df_valid[
        (df_valid["fecha"] < "2000-01-01") | (df_valid["fecha"] > "2023-12-31")
    ]
    print(f"\n[B] Duplicados (estacion_id, fecha) sin PARA: {duplicados}")
    print(f"    Registros fuera de 2000-2023: {len(fuera_rango)}")

    rango_completo = pd.date_range("2000-01-01", "2023-12-31", freq="D")
    estaciones_18 = sorted(df_valid["estacion_id"].unique())
    idx = pd.MultiIndex.from_product(
        [estaciones_18, rango_completo], names=["estacion_id", "fecha"]
    )
    panel = (
        df_valid.drop_duplicates(subset=["estacion_id", "fecha"])
        .set_index(["estacion_id", "fecha"])
        .reindex(idx)
        .reset_index()
        .sort_values(["estacion_id", "fecha"])
        .reset_index(drop=True)
    )
    print(f"    Panel balanceado de 18 estaciones: {panel.shape} (esperado: 157788 filas)")

    # -------------------------------------------------------------------------
    # C. CONTROL DE CALIDAD FÍSICO Y CONSISTENCIA INTERNA (C04)
    # -------------------------------------------------------------------------
    qc_flags = {
        "lluvia_negativa (< 0)": (panel["lluvia"] < 0).sum(),
        "lluvia_extrema (> 300 mm/d)": (panel["lluvia"] > 300).sum(),
        "tmin > tmed": (panel["temp_min"] > panel["temp_med"]).sum(),
        "tmed > tmax": (panel["temp_med"] > panel["temp_max"]).sum(),
        "tmin > tmax": (panel["temp_min"] > panel["temp_max"]).sum(),
        "tmed < -5 C": (panel["temp_med"] < -5).sum(),
        "tmed > 45 C": (panel["temp_med"] > 45).sum(),
        "tmin < -10 C": (panel["temp_min"] < -10).sum(),
        "tmax > 48 C": (panel["temp_max"] > 48).sum(),
    }

    # Saltos térmicos diarios >= 20 C dentro de la misma estación (días consecutivos)
    diff_tmed = panel.groupby("estacion_id")["temp_med"].diff().abs()
    qc_flags["salto_diario_|dTmed| >= 20 C"] = (diff_tmed >= 20).sum()

    print("\n[C] Resumen de Control de Calidad (QC) sobre valores diarios:")
    qc_df = pd.DataFrame(
        [{"regla_qc": k, "conteo": int(v)} for k, v in qc_flags.items()]
    )
    print(qc_df.to_string(index=False))
    qc_df.to_csv(TABLAS_DIR / "qc_diario_resumen.csv", index=False)

    # Guardar detalle de cualquier anomalía detectada para inspección
    anomalias = panel[
        (panel["lluvia"] < 0)
        | (panel["lluvia"] > 300)
        | (panel["temp_min"] > panel["temp_med"])
        | (panel["temp_med"] > panel["temp_max"])
        | (panel["temp_min"] > panel["temp_max"])
        | (panel["temp_med"] < -5)
        | (panel["temp_med"] > 45)
        | (panel["temp_min"] < -10)
        | (panel["temp_max"] > 48)
    ][["estacion_id", "fecha", "lluvia", "temp_min", "temp_med", "temp_max"]]
    if len(anomalias) > 0:
        anomalias.to_csv(TABLAS_DIR / "qc_diario_anomalias_detalle.csv", index=False)
        print(f"    -> Detalle exportado en output/tablas/qc_diario_anomalias_detalle.csv ({len(anomalias)} filas)")

    # -------------------------------------------------------------------------
    # D. COMPLETITUD POR ESTACIÓN Y VARIABLE (SIN PARA) - C02 / C08
    # -------------------------------------------------------------------------
    panel["anio"] = panel["fecha"].dt.year
    comp_est = (
        panel.groupby("estacion_id")
        .agg(
            nulos_lluvia=("lluvia", lambda s: int(s.isna().sum())),
            nulos_tmed=("temp_med", lambda s: int(s.isna().sum())),
            nulos_tmin=("temp_min", lambda s: int(s.isna().sum())),
            nulos_tmax=("temp_max", lambda s: int(s.isna().sum())),
        )
        .reset_index()
    )
    comp_est["pct_comp_lluvia"] = (1 - comp_est["nulos_lluvia"] / 8766) * 100
    comp_est["pct_comp_tmed"] = (1 - comp_est["nulos_tmed"] / 8766) * 100
    print("\n[D] Faltantes diarios por estación (18 estaciones, sobre 8,766 días):")
    print(comp_est.sort_values("nulos_lluvia", ascending=False).to_string(index=False))
    comp_est.to_csv(TABLAS_DIR / "cobertura_diaria_estaciones.csv", index=False)

    # -------------------------------------------------------------------------
    # E. AUDITORÍA CRÍTICA DE C01: MESES INCOMPLETOS DE LLUVIA (>= 25 VS 100%)
    # -------------------------------------------------------------------------
    panel["fecha_mes"] = panel["fecha"].dt.to_period("M").dt.to_timestamp()
    panel["dias_mes"] = panel["fecha"].dt.days_in_month

    mensual_audit = (
        panel.groupby(["estacion_id", "fecha_mes"])
        .agg(
            dias_mes=("dias_mes", "first"),
            lluvia_validos=("lluvia", "count"),
            lluvia_faltantes=("lluvia", lambda s: int(s.isna().sum())),
            lluvia_suma_parcial=("lluvia", "sum"),
            tmed_validos_raw=("temp_med", "count"),
        )
        .reset_index()
    )

    def clasificar_mes_lluvia(row):
        if row["lluvia_validos"] == row["dias_mes"]:
            return "1_completo_100pct"
        if row["lluvia_validos"] >= 25:
            return "2_incompleto_25a30d"
        return "3_excluido_lt25d"

    mensual_audit["categoria_lluvia"] = mensual_audit.apply(clasificar_mes_lluvia, axis=1)
    resumen_c01 = (
        mensual_audit["categoria_lluvia"]
        .value_counts()
        .sort_index()
        .reset_index()
    )
    resumen_c01.columns = ["categoria", "meses_estacion"]
    resumen_c01["porcentaje_5184"] = resumen_c01["meses_estacion"] / len(mensual_audit) * 100

    print("\n[E] Auditoría C01 — Meses-estación de lluvia (total = 5,184):")
    print(resumen_c01.to_string(index=False))

    incompletos_25 = mensual_audit[
        mensual_audit["categoria_lluvia"] == "2_incompleto_25a30d"
    ].copy()
    incompletos_25.to_csv(TABLAS_DIR / "auditoria_c01_meses_lluvia_incompletos_25a30.csv", index=False)
    print(
        f"    -> Meses incompletos que antes aprobaban >=25 días: {len(incompletos_25)} "
        "(guardados en output/tablas/auditoria_c01_meses_lluvia_incompletos_25a30.csv)"
    )

    # -------------------------------------------------------------------------
    # F. EVALUACIÓN EMPÍRICA DE CAPA 1: (TMIN + TMAX)/2 VS TMED OBSERVADA (C03)
    # -------------------------------------------------------------------------
    val_c1 = panel.dropna(subset=["temp_med", "temp_min", "temp_max"]).copy()
    val_c1["tmed_c1"] = (val_c1["temp_min"] + val_c1["temp_max"]) / 2.0
    val_c1["err"] = val_c1["tmed_c1"] - val_c1["temp_med"]

    eval_c1_est = (
        val_c1.groupby("estacion_id")
        .agg(
            n=("err", "size"),
            sesgo_medio=("err", "mean"),
            mae=("err", lambda s: s.abs().mean()),
            rmse=("err", lambda s: np.sqrt(np.mean(s ** 2))),
        )
        .reset_index()
        .sort_values("sesgo_medio", key=lambda s: s.abs(), ascending=False)
    )
    print("\n[F] Sesgo empírico de Capa 1 [(Tmin+Tmax)/2 - Tmed] por estación:")
    print(eval_c1_est.to_string(index=False))
    eval_c1_est.to_csv(TABLAS_DIR / "auditoria_c03_sesgo_capa1.csv", index=False)

    # -------------------------------------------------------------------------
    # G. VERIFICAR DÓNDE CAEN LOS 9 RESIDUALES DE TMED EN EL FLUJO ACTUAL
    # -------------------------------------------------------------------------
    meta_18 = meta[meta["Estación"] != "PARA"].copy().reset_index(drop=True)
    dist_mat = haversine_matrix(meta_18["latitud"].values, meta_18["longitud"].values)
    np.fill_diagonal(dist_mat, np.inf)
    vecino_idx = np.argmin(dist_mat, axis=1)
    mapa_vecinos = dict(
        zip(meta_18["Estación"].values, meta_18["Estación"].values[vecino_idx])
    )

    # Simulación exacta de tus 3 capas actuales para ubicar los 9 residuales
    p_sim = panel[["estacion_id", "fecha", "temp_med", "temp_min", "temp_max"]].copy()
    m_c1 = p_sim["temp_med"].isna() & p_sim["temp_min"].notna() & p_sim["temp_max"].notna()
    p_sim.loc[m_c1, "temp_med"] = (p_sim.loc[m_c1, "temp_min"] + p_sim.loc[m_c1, "temp_max"]) / 2.0

    is_null = p_sim["temp_med"].isna()
    cambio = (p_sim["estacion_id"] != p_sim["estacion_id"].shift()) | (is_null != is_null.shift())
    bloque_id = cambio.cumsum()
    gap_size = p_sim[is_null].groupby(bloque_id)["temp_med"].transform("size")
    p_sim["gap_size"] = gap_size.fillna(0).astype(int)
    interp = p_sim.groupby("estacion_id")["temp_med"].transform(lambda s: s.interpolate(method="linear"))
    p_sim["tmed_imp"] = p_sim["temp_med"]
    m_c2 = (p_sim["gap_size"] > 0) & (p_sim["gap_size"] <= 3)
    p_sim.loc[m_c2, "tmed_imp"] = interp.loc[m_c2]

    p_sim["vecina"] = p_sim["estacion_id"].map(mapa_vecinos)
    lookup = p_sim[["estacion_id", "fecha", "tmed_imp"]].rename(
        columns={"estacion_id": "vecina", "tmed_imp": "tmed_vec"}
    )
    p_sim = p_sim.merge(lookup, on=["vecina", "fecha"], how="left")
    m_c3 = p_sim["tmed_imp"].isna()
    p_sim.loc[m_c3, "tmed_imp"] = p_sim.loc[m_c3, "tmed_vec"]

    residuales = p_sim[p_sim["tmed_imp"].isna()][["estacion_id", "fecha", "vecina"]]
    print(f"\n[G] Residuales sin imputar tras las 3 capas originales: {len(residuales)}")
    if len(residuales) > 0:
        print(residuales.to_string(index=False))

    print("\nAuditoría completada. Tablas guardadas en output/tablas/.")


if __name__ == "__main__":
    main()