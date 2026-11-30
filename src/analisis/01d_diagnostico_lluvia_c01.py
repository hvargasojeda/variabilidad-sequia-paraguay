"""
01d_diagnostico_lluvia_c01.py (corregido: rng.permutation + evaluación 1d y 2d)
"""

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "data" / "crudo"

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


def main() -> None:
    raw = pd.read_csv(RAW_DIR / "db_climapy.csv")
    meta = pd.read_csv(RAW_DIR / "estaciones_paraguay.csv")
    raw["estacion_id"] = raw["Código"].replace(CODIGOS_ESTACION)
    raw["fecha"] = pd.to_datetime(raw["Date"], errors="coerce")

    df = raw[(raw["estacion_id"] != "PARA") & (raw["fecha"].notna())].copy()
    df = df.rename(columns={"rain_mm": "lluvia"})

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

    panel["fecha_mes"] = panel["fecha"].dt.to_period("M").dt.to_timestamp()
    panel["dias_mes"] = panel["fecha"].dt.days_in_month
    m = (
        panel.groupby(["estacion_id", "fecha_mes"])
        .agg(dias_mes=("dias_mes", "first"), validos=("lluvia", "count"))
        .reset_index()
        .sort_values(["estacion_id", "fecha_mes"])
    )
    m["ok_100"] = (m["validos"] == m["dias_mes"]).astype(int)

    meta_18 = meta[meta["Estación"] != "PARA"].copy().reset_index(drop=True)
    dist_mat = haversine_matrix(meta_18["latitud"].values, meta_18["longitud"].values)
    np.fill_diagonal(dist_mat, np.inf)
    vec_idx = np.argmin(dist_mat, axis=1)
    mapa_vec = dict(zip(meta_18["Estación"].values, meta_18["Estación"].values[vec_idx]))

    wide_rain = panel.pivot(index="fecha", columns="estacion_id", values="lluvia")
    meses_all = wide_rain.index.month
    rng = np.random.default_rng(42)

    meses_100 = m[m["ok_100"] == 1][["estacion_id", "fecha_mes"]]

    for gap_len in [1, 2]:
        err_cero, err_nr = [], []
        for est in estaciones:
            vec = mapa_vec[est]
            s_est = wide_rain[est]
            s_vec = wide_rain[vec]
            ratio_mes = {}
            for mm in range(1, 13):
                sel = (meses_all == mm) & s_est.notna() & s_vec.notna()
                mean_e, mean_v = s_est[sel].mean(), s_vec[sel].mean()
                ratio_mes[mm] = (mean_e / mean_v) if mean_v > 0 else 1.0

            est_meses = rng.permutation(
                meses_100[meses_100["estacion_id"] == est]["fecha_mes"].to_numpy()
            )
            for fm in est_meses[:40]:
                fm_ts = pd.Timestamp(fm)
                mask_m = (wide_rain.index >= fm_ts) & (wide_rain.index < fm_ts + pd.offsets.MonthBegin(1))
                dias_m = wide_rain.index[mask_m]
                valid_vec = s_vec.loc[dias_m].notna().to_numpy()
                cand = [
                    i for i in range(len(dias_m) - gap_len + 1)
                    if valid_vec[i : i + gap_len].all()
                ]
                if not cand:
                    continue
                i0 = int(rng.choice(cand))
                d_drop = dias_m[i0 : i0 + gap_len]
                real_tot = float(s_est.loc[dias_m].sum())
                parcial_tot = float(s_est.loc[dias_m].drop(d_drop).sum())
                est_nr_drop = float((s_vec.loc[d_drop] * ratio_mes[fm_ts.month]).sum())
                nr_tot = parcial_tot + est_nr_drop

                err_cero.append(parcial_tot - real_tot)
                err_nr.append(nr_tot - real_tot)

        err_cero, err_nr = np.array(err_cero), np.array(err_nr)
        print(f"\n=== HOLD-OUT MENSUAL DE LLUVIA (brecha oculta = {gap_len} día(s), n={len(err_cero)} meses) ===")
        print(f"  Suma parcial (0 mm implícito): Sesgo = {err_cero.mean():6.2f} mm/mes | MAE = {np.abs(err_cero).mean():6.2f} mm | RMSE = {np.sqrt(np.mean(err_cero**2)):6.2f} mm")
        print(f"  Razón normal vecina ({gap_len}d):      Sesgo = {err_nr.mean():6.2f} mm/mes | MAE = {np.abs(err_nr).mean():6.2f} mm | RMSE = {np.sqrt(np.mean(err_nr**2)):6.2f} mm")


if __name__ == "__main__":
    main()