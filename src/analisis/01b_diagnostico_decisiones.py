"""
01b_diagnostico_decisiones.py
Cuantifica el impacto de criterios estrictos de lluvia (C01 + C02) y separa
errores graves de temperatura de los desfases menores por frentes fríos (C04).
"""

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "crudo"
TABLAS_DIR = BASE_DIR / "output" / "tablas"

CODIGOS_ESTACION = {
    86068: "MCAL", 86086: "PTOC", 86097: "PJC", 86128: "PCOL",
    86134: "CONC", 86170: "GBRU", 86185: "SPED", 86192: "SEST",
    86210: "SGUA", 86218: "LUQUE", 86221: "PARA", 86233: "VILL",
    86234: "COVIE", 86246: "MINGA", 86255: "PILAR", 86260: "SJBA",
    86268: "CAAZ", 86285: "CMEZA", 86297: "ENCAR",
}

def main() -> None:
    raw = pd.read_csv(RAW_DIR / "db_climapy.csv")
    raw["estacion_id"] = raw["Código"].replace(CODIGOS_ESTACION)
    raw["fecha"] = pd.to_datetime(raw["Date"], errors="coerce")

    df = raw[(raw["estacion_id"] != "PARA") & (raw["fecha"].notna())].copy()
    df = df.rename(columns={
        "rain_mm": "lluvia", "tmed_C": "temp_med",
        "tmin_C": "temp_min", "tmax_C": "temp_max"
    })

    rango = pd.date_range("2000-01-01", "2023-12-31", freq="D")
    idx = pd.MultiIndex.from_product(
        [sorted(df["estacion_id"].unique()), rango],
        names=["estacion_id", "fecha"]
    )
    panel = (
        df.drop_duplicates(subset=["estacion_id", "fecha"])
        .set_index(["estacion_id", "fecha"])
        .reindex(idx)
        .reset_index()
        .sort_values(["estacion_id", "fecha"])
    )

    # 1. Severidad de inconsistencias térmicas
    d_min_med = panel["temp_min"] - panel["temp_med"]
    d_med_max = panel["temp_med"] - panel["temp_max"]
    print("=== 1. SEVERIDAD DE INCONSISTENCIAS TÉRMICAS (C04) ===")
    print(f"tmin > tmax (imposible):                 {(panel['temp_min'] > panel['temp_max']).sum()}")
    print(f"tmed > tmax (cualquier magnitud):        {(d_med_max > 0).sum()}")
    print(f"tmed > tmax + 0.5 C:                     {(d_med_max > 0.5).sum()}")
    print(f"tmed > tmax + 2.0 C:                     {(d_med_max > 2.0).sum()}")
    print(f"tmin > tmed (cualquier magnitud):        {(d_min_med > 0).sum()}")
    print(f"tmin > tmed + 1.0 C:                     {(d_min_med > 1.0).sum()}")
    print(f"tmin > tmed + 2.0 C:                     {(d_min_med > 2.0).sum()}")
    print(f"tmin > tmed + 4.0 C:                     {(d_min_med > 4.0).sum()}")

    # Exportar solo errores térmicos severos para inspección visual
    severos = panel[
        (panel["temp_min"] > panel["temp_max"])
        | (d_med_max > 1.0)
        | (d_min_med > 4.0)
    ][["estacion_id", "fecha", "lluvia", "temp_min", "temp_med", "temp_max"]]
    severos.to_csv(TABLAS_DIR / "qc_errores_termicos_severos.csv", index=False)
    print(f"Errores severos exportados (tmin>tmax | tmed>tmax+1 | tmin>tmed+4): {len(severos)}")

    # 2. Desglose de los 451 meses incompletos de lluvia y su impacto en ventanas de 6 meses
    panel["fecha_mes"] = panel["fecha"].dt.to_period("M").dt.to_timestamp()
    panel["dias_mes"] = panel["fecha"].dt.days_in_month

    m = (
        panel.groupby(["estacion_id", "fecha_mes"])
        .agg(dias_mes=("dias_mes", "first"), validos=("lluvia", "count"))
        .reset_index()
    )
    m["faltantes"] = m["dias_mes"] - m["validos"]

    print("\n=== 2. DISTRIBUCIÓN DE DÍAS FALTANTES EN LOS 451 MESES (25-30 DÍAS) ===")
    sub_451 = m[(m["validos"] >= 25) & (m["faltantes"] > 0)]
    print(sub_451["faltantes"].value_counts().sort_index().to_string())

    print("\n=== 3. COBERTURA EFECTIVA DE VENTANAS SPEI-6 SEGÚN REGLA DE LLUVIA (C01 + C02) ===")
    # Ventana de 6 meses válidos consecutivos (ene-may 2000 quedan fuera -> máximo teórico = 18 * 283 = 5,094)
    m = m.sort_values(["estacion_id", "fecha_mes"]).reset_index(drop=True)
    for nombre, cond in [
        ("Estricta (0 días faltantes / 100%)", m["faltantes"] == 0),
        ("Tolerancia <= 1 día faltante", m["faltantes"] <= 1),
        ("Tolerancia <= 2 días faltantes", m["faltantes"] <= 2),
        ("Regla original (>= 25 días válidos)", m["validos"] >= 25),
    ]:
        m["ok"] = cond.astype(int)
        # 6 meses consecutivos válidos dentro de cada estación
        win_ok = (
            m.groupby("estacion_id")["ok"]
            .transform(lambda s: s.rolling(6, min_periods=6).sum() == 6)
        )
        n_meses_ok = int(cond.sum())
        n_spei_ok = int(win_ok.sum())
        print(
            f"{nombre:38s} -> Meses lluvia válidos: {n_meses_ok:4d}/5184 ({n_meses_ok/5184*100:5.2f}%) "
            f"| SPEI-6 válidos (sobre 5094): {n_spei_ok:4d} ({n_spei_ok/5094*100:5.2f}%)"
        )

if __name__ == "__main__":
    main()