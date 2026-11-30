"""
03_spei_y_sensibilidad.py (corregido: gammaln sin overflow + detalle de recortes y SW por grupo)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import gamma as gamma_dist, kstest, norm, pearson3, shapiro

BASE_DIR = Path(__file__).resolve().parents[2]
PROC_DIR = BASE_DIR / "data" / "procesado"
TABLAS_DIR = BASE_DIR / "output" / "tablas"
TABLAS_DIR.mkdir(parents=True, exist_ok=True)

CLIP_EPS = 1e-6
DIA_MEDIO_MES = {
    1: 15, 2: 46, 3: 74, 4: 105, 5: 135, 6: 166,
    7: 196, 8: 227, 9: 258, 10: 288, 11: 319, 12: 349,
}


def duracion_dia_astronomica(lat_deg: float, mes: int) -> float:
    phi = np.radians(lat_deg)
    j = DIA_MEDIO_MES[mes]
    delta = 0.409 * np.sin((2.0 * np.pi / 365.0) * j - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    return float((24.0 / np.pi) * ws)


def radiacion_extraterrestre_mm_dia(lat_deg: float, mes: int) -> float:
    phi = np.radians(lat_deg)
    j = DIA_MEDIO_MES[mes]
    dr = 1.0 + 0.033 * np.cos((2.0 * np.pi / 365.0) * j)
    delta = 0.409 * np.sin((2.0 * np.pi / 365.0) * j - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    ra_mj = (24.0 * 60.0 / np.pi) * 0.0820 * dr * (
        ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws)
    )
    return float(0.408 * ra_mj)


def calcular_etp_thornthwaite(df_est: pd.DataFrame, lat: float) -> pd.Series:
    t_pos = df_est["temp_media"].clip(lower=0.0)
    i_mensual = (t_pos / 5.0) ** 1.514
    anio = df_est["fecha"].dt.year
    I_anual = i_mensual.groupby(anio).transform("sum")
    a = (6.75e-7 * I_anual**3) - (7.71e-5 * I_anual**2) + (1.792e-2 * I_anual) + 0.49239
    etp_sin = (16.0 * ((10.0 * t_pos) / I_anual) ** a).where(t_pos > 0, 0.0)
    mes = df_est["fecha"].dt.month
    dias_mes = df_est["fecha"].dt.days_in_month
    n_horas = mes.map(lambda m: duracion_dia_astronomica(lat, m))
    return etp_sin * (n_horas / 12.0) * (dias_mes / 30.0)


def calcular_etp_hargreaves(df_est: pd.DataFrame, lat: float) -> pd.Series:
    mes = df_est["fecha"].dt.month
    dias_mes = df_est["fecha"].dt.days_in_month
    ra_mm_d = mes.map(lambda m: radiacion_extraterrestre_mm_dia(lat, m))
    rango_t = (df_est["tmax_media"] - df_est["tmin_media"]).clip(lower=0.0)
    return 0.0023 * ra_mm_d * (df_est["temp_media"] + 17.8) * np.sqrt(rango_t) * dias_mes


def l_moments_unbiased(x: np.ndarray) -> tuple[float, float, float]:
    xs = np.sort(x)
    n = len(xs)
    idx = np.arange(n, dtype=float)
    b0 = float(np.mean(xs))
    b1 = float(np.sum(idx * xs) / (n * (n - 1)))
    b2 = float(np.sum(idx * (idx - 1.0) * xs) / (n * (n - 1) * (n - 2)))
    l1 = b0
    l2 = 2.0 * b1 - b0
    l3 = 6.0 * b2 - 6.0 * b1 + b0
    t3 = l3 / l2 if l2 > 0 else 0.0
    return l1, l2, t3


def cdf_pearson3_lmom(x_eval: np.ndarray, sample_fit: np.ndarray) -> np.ndarray:
    l1, l2, t3 = l_moments_unbiased(sample_fit)
    if l2 <= 0:
        return np.full_like(x_eval, np.nan, dtype=float)
    if abs(t3) < 1e-3:
        return norm.cdf(x_eval, loc=l1, scale=l2 * np.sqrt(np.pi))
    at3 = abs(t3)
    if at3 < 1.0 / 3.0:
        z = 3.0 * np.pi * t3**2
        alpha = (1.0 + 0.2906 * z) / (z + 0.1882 * z**2 + 0.0442 * z**3)
    else:
        z = 1.0 - at3
        if z <= 0:
            return np.full_like(x_eval, np.nan, dtype=float)
        alpha = (0.36067 * z - 0.59567 * z**2 + 0.25361 * z**3) / (
            1.0 - 2.78861 * z + 2.56096 * z**2 - 0.77045 * z**3
        )
    if alpha > 1e6:
        return norm.cdf(x_eval, loc=l1, scale=l2 * np.sqrt(np.pi))
    skew = np.sign(t3) * (2.0 / np.sqrt(alpha))
    sigma = l2 * np.sqrt(np.pi * alpha) * np.exp(gammaln(alpha) - gammaln(alpha + 0.5))
    return pearson3.cdf(x_eval, skew=skew, loc=l1, scale=sigma)


def cdf_glo_lmom(x_eval: np.ndarray, sample_fit: np.ndarray) -> tuple[np.ndarray, bool]:
    l1, l2, t3 = l_moments_unbiased(sample_fit)
    if l2 <= 0:
        return np.full_like(x_eval, np.nan, dtype=float), True
    k = -t3
    t3_neg = bool(t3 <= 0)
    if abs(k) < 1e-6:
        y = (x_eval - l1) / l2
        return 1.0 / (1.0 + np.exp(-np.clip(y, -50, 50))), t3_neg
    if abs(k) >= 0.99:
        k = np.sign(k) * 0.99
    alpha = (l2 * np.sin(k * np.pi)) / (k * np.pi)
    xi = l1 - alpha * ((1.0 / k) - (np.pi / np.sin(k * np.pi)))
    arg = 1.0 - k * (x_eval - xi) / alpha
    cdf = np.empty_like(x_eval, dtype=float)
    valid = arg > 0
    y = np.zeros_like(x_eval, dtype=float)
    y[valid] = -(1.0 / k) * np.log(arg[valid])
    cdf[valid] = 1.0 / (1.0 + np.exp(-np.clip(y[valid], -50, 50)))
    cdf[~valid] = 0.0 if k < 0 else 1.0
    return cdf, t3_neg


def estandarizar_por_mes(df: pd.DataFrame, col_acum: str, metodo: str) -> tuple[pd.Series, dict]:
    out = pd.Series(np.nan, index=df.index, dtype=float)
    n_clips, n_fallos, n_t3_neg, n_grupos = 0, 0, 0, 0
    sizes, sw_pass = [], []

    for (_, _), grp in df.groupby(["estacion_id", df["fecha"].dt.month]):
        vals = grp[col_acum].dropna().to_numpy()
        n_grupos += 1
        sizes.append(len(vals))
        if len(vals) < 10:
            n_fallos += 1
            continue
        x_eval = grp[col_acum].to_numpy()
        valid_mask = np.isfinite(x_eval)
        cdf = np.full(len(x_eval), np.nan, dtype=float)

        try:
            if metodo == "pe3_lmom":
                cdf[valid_mask] = cdf_pearson3_lmom(x_eval[valid_mask], vals)
            elif metodo == "pe3_mle":
                params = pearson3.fit(vals)
                cdf[valid_mask] = pearson3.cdf(x_eval[valid_mask], *params)
            elif metodo == "glo_lmom":
                c_vals, t3_neg = cdf_glo_lmom(x_eval[valid_mask], vals)
                cdf[valid_mask] = c_vals
                if t3_neg:
                    n_t3_neg += 1
            elif metodo == "gamma_spi":
                q = float(np.mean(vals == 0))
                pos = vals[vals > 0]
                if len(pos) < 5:
                    n_fallos += 1
                    continue
                shape, _, scale = gamma_dist.fit(pos, floc=0)
                xv = x_eval[valid_mask]
                g_cdf = np.where(xv > 0, gamma_dist.cdf(xv, shape, loc=0, scale=scale), 0.0)
                cdf[valid_mask] = q + (1.0 - q) * g_cdf
        except Exception:
            n_fallos += 1
            continue

        c_valid = cdf[valid_mask]
        if not np.isfinite(c_valid).all():
            n_fallos += 1
            continue
        n_clips += int(((c_valid <= CLIP_EPS) | (c_valid >= 1.0 - CLIP_EPS)).sum())
        z_valid = norm.ppf(np.clip(c_valid, CLIP_EPS, 1.0 - CLIP_EPS))
        if len(z_valid) >= 3:
            _, p_sw = shapiro(z_valid)
            sw_pass.append(p_sw > 0.05)

        z = np.full(len(x_eval), np.nan, dtype=float)
        z[valid_mask] = z_valid
        out.loc[grp.index] = z

    valid_z = out.dropna().to_numpy()
    ks_stat, ks_p = kstest(valid_z, "norm") if len(valid_z) > 0 else (np.nan, np.nan)
    diag = {
        "metodo": metodo,
        "grupos_216": n_grupos,
        "n_min_grupo": int(min(sizes)) if sizes else 0,
        "n_med_grupo": float(np.median(sizes)) if sizes else 0.0,
        "n_fallos": n_fallos,
        "n_t3_no_pos": n_t3_neg,
        "n_clips_eps": n_clips,
        "pct_grupos_SW_p05": float(np.mean(sw_pass) * 100.0) if sw_pass else np.nan,
        "n_validos": int(out.notna().sum()),
        "media": float(out.mean()),
        "std": float(out.std()),
        "min": float(out.min()),
        "max": float(out.max()),
        "ks_stat": float(ks_stat),
        "ks_p": float(ks_p),
    }
    return out, diag


def clasificar_sequia(s: pd.Series) -> pd.Series:
    conds = [s <= -2.0, (s > -2.0) & (s <= -1.5), (s > -1.5) & (s <= -1.0), s > -1.0]
    cats = ["Extrema", "Severa", "Moderada", "No_Sequia"]
    return pd.Series(np.select(conds, cats, default="NaN"), index=s.index).where(s.notna(), np.nan)


def resumen_metricas_rapido(df: pd.DataFrame, col: str, nombre: str) -> dict:
    sub = df.dropna(subset=[col]).copy()
    sub["anio"] = sub["fecha"].dt.year
    in_drought = sub[col] <= -1.0
    sev_ext = sub[col] <= -1.5
    p1 = sub[sub["anio"] <= 2011][col]
    p2 = sub[sub["anio"] >= 2012][col]
    return {
        "variante": nombre,
        "n_spei6": int(len(sub)),
        "pct_meses_seq_le_-1": float(in_drought.mean() * 100),
        "pct_meses_sev_le_-1.5": float(sev_ext.mean() * 100),
        "intensidad_media_seq": float(sub.loc[in_drought, col].mean()),
        "minimo_abs": float(sub[col].min()),
        "pct_seq_2000_2011": float((p1 <= -1.0).mean() * 100),
        "pct_seq_2012_2023": float((p2 <= -1.0).mean() * 100),
        "pct_seq_2020": float((sub.loc[sub["anio"] == 2020, col] <= -1.0).mean() * 100),
    }


def main() -> None:
    print("=" * 72)
    print("ETAPA 2 (CORREGIDA): SPEI-6 Y ANÁLISIS DE SENSIBILIDAD (C05-C08)")
    print("=" * 72)

    mensual = pd.read_csv(PROC_DIR / "datos_mensuales_limpios.csv", parse_dates=["fecha"])
    meta = pd.read_csv(PROC_DIR / "metadata_estaciones_finales.csv")
    diario = pd.read_csv(PROC_DIR / "panel_diario_limpio.csv", parse_dates=["fecha"])

    diario["fecha_mes"] = diario["fecha"].dt.to_period("M").dt.to_timestamp()
    g_ext = diario.groupby(["estacion_id", "fecha_mes"])
    ext_m = pd.DataFrame({
        "tmin_media": g_ext["temp_min_qc"].mean().where(g_ext["temp_min_qc"].count() >= 25, np.nan),
        "tmax_media": g_ext["temp_max_qc"].mean().where(g_ext["temp_max_qc"].count() >= 25, np.nan),
    }).reset_index().rename(columns={"fecha_mes": "fecha"})

    df = mensual.merge(meta, on="estacion_id").merge(ext_m, on=["estacion_id", "fecha"], how="left")
    df = df.sort_values(["estacion_id", "fecha"]).reset_index(drop=True)

    df["etp_thorn"] = np.nan
    df["etp_harg"] = np.nan
    for _, grp in df.groupby("estacion_id"):
        lat = float(grp["latitud"].iloc[0])
        df.loc[grp.index, "etp_thorn"] = calcular_etp_thornthwaite(grp, lat)
        df.loc[grp.index, "etp_harg"] = calcular_etp_hargreaves(grp, lat)

    df["D_val_thorn"] = df["lluvia_total_validada"] - df["etp_thorn"]
    df["D_est_thorn"] = df["lluvia_total_estricta"] - df["etp_thorn"]
    df["D_ori_thorn"] = df["lluvia_total_orig25"] - df["etp_thorn"]
    df["D_val_harg"] = df["lluvia_total_validada"] - df["etp_harg"]

    for col_in, col_out in [
        ("D_val_thorn", "D6_val_thorn"),
        ("D_est_thorn", "D6_est_thorn"),
        ("D_ori_thorn", "D6_ori_thorn"),
        ("D_val_harg", "D6_val_harg"),
        ("lluvia_total_validada", "P6_val"),
    ]:
        df[col_out] = df.groupby("estacion_id")[col_in].transform(lambda s: s.rolling(6, min_periods=6).sum())

    diags = []
    variantes = [
        ("spei6_pe3_lmom", "D6_val_thorn", "pe3_lmom"),
        ("spei6_pe3_mle", "D6_val_thorn", "pe3_mle"),
        ("spei6_glo_lmom", "D6_val_thorn", "glo_lmom"),
        ("spei6_estricta_pe3", "D6_est_thorn", "pe3_lmom"),
        ("spei6_orig25_pe3", "D6_ori_thorn", "pe3_lmom"),
        ("spei6_harg_pe3", "D6_val_harg", "pe3_lmom"),
        ("spi6_gamma", "P6_val", "gamma_spi"),
    ]
    for col_res, col_d6, met in variantes:
        s_z, d_info = estandarizar_por_mes(df, col_d6, met)
        df[col_res] = s_z
        d_info["columna"] = col_res
        diags.append(d_info)

    diag_df = pd.DataFrame(diags)[[
        "columna", "metodo", "n_validos", "n_min_grupo", "n_med_grupo",
        "n_fallos", "n_t3_no_pos", "n_clips_eps", "pct_grupos_SW_p05",
        "media", "std", "min", "max", "ks_stat", "ks_p"
    ]]
    print("\n[1] Diagnóstico de ajuste por distribución y variante (216 grupos estación-mes):")
    print(diag_df.to_string(index=False, float_format=lambda x: f"{x:7.3f}"))
    diag_df.to_csv(TABLAS_DIR / "tabla_c07_diagnostico_distribuciones.csv", index=False)

    # Listar casos recortados en la serie principal
    clips_df = df[df["spei6_pe3_lmom"].abs() >= 4.7][["estacion_id", "fecha", "D6_val_thorn", "spei6_pe3_lmom"]]
    if len(clips_df) > 0:
        print(f"\n[1b] Observaciones recortadas en spei6_pe3_lmom ({len(clips_df)}):")
        print(clips_df.to_string(index=False))

    df["clase_pe3_lmom"] = clasificar_sequia(df["spei6_pe3_lmom"])
    df["clase_glo_lmom"] = clasificar_sequia(df["spei6_glo_lmom"])
    df["clase_pe3_mle"] = clasificar_sequia(df["spei6_pe3_mle"])
    comp_glo = df.dropna(subset=["clase_pe3_lmom", "clase_glo_lmom"])
    comp_mle = df.dropna(subset=["clase_pe3_lmom", "clase_pe3_mle"])
    print("\n[2] Concordancia de categorías de sequía (C07):")
    print(f"    - PE3 (L-mom) vs GLO (L-mom): {(comp_glo['clase_pe3_lmom'] == comp_glo['clase_glo_lmom']).mean()*100:.2f}% | r = {comp_glo['spei6_pe3_lmom'].corr(comp_glo['spei6_glo_lmom']):.5f}")
    print(f"    - PE3 (L-mom) vs PE3 (MLE):   {(comp_mle['clase_pe3_lmom'] == comp_mle['clase_pe3_mle']).mean()*100:.2f}% | r = {comp_mle['spei6_pe3_lmom'].corr(comp_mle['spei6_pe3_mle']):.5f}")

    sens_df = pd.DataFrame([
        resumen_metricas_rapido(df, "spei6_pe3_lmom", "1. Principal (Val 1-3d + Thornthwaite + PE3 L-mom)"),
        resumen_metricas_rapido(df, "spei6_glo_lmom", "2. Dist. alternativa (GLO / Log-Logística L-mom)"),
        resumen_metricas_rapido(df, "spei6_pe3_mle", "3. Estimación alternativa (PE3 MLE)"),
        resumen_metricas_rapido(df, "spei6_estricta_pe3", "4. Lluvia estricta 100% sin imputar (C01)"),
        resumen_metricas_rapido(df, "spei6_orig25_pe3", "5. Regla previa lluvia >=25d (C01)"),
        resumen_metricas_rapido(df, "spei6_harg_pe3", "6. ETP Hargreaves-Samani (C08)"),
        resumen_metricas_rapido(df, "spi6_gamma", "7. Solo precipitación SPI-6 Gamma (C08)"),
    ])
    print("\n[3] Comparación de sensibilidad entre variantes (C01, C07, C08):")
    print(sens_df.to_string(index=False, float_format=lambda x: f"{x:6.2f}"))
    sens_df.to_csv(TABLAS_DIR / "tabla_c01_c08_sensibilidad_indices.csv", index=False)

    med_mes = df.groupby(df["fecha"].dt.month)["spei6_pe3_lmom"].agg(["count", "median", "mean", "min", "max"])
    print("\n[4] Verificación C05 — Distribución mensual del SPEI-6 estandarizado por mes:")
    print(med_mes.to_string(float_format=lambda x: f"{x:6.3f}"))

    cols_save = [
        "estacion_id", "fecha", "latitud", "longitud", "region",
        "lluvia_total_validada", "lluvia_total_estricta", "temp_media",
        "etp_thorn", "etp_harg",
        "spei6_pe3_lmom", "spei6_glo_lmom", "spei6_pe3_mle",
        "spei6_estricta_pe3", "spei6_orig25_pe3", "spei6_harg_pe3", "spi6_gamma",
    ]
    df[cols_save].to_csv(PROC_DIR / "spei6_recalculado.csv", index=False, float_format="%.5f")
    print("\nDataset actualizado en data/procesado/spei6_recalculado.csv.")


if __name__ == "__main__":
    main()