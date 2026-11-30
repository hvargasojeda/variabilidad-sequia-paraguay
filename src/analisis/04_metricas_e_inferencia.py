"""
04_metricas_e_inferencia.py
Etapa 3 (C09, C10, C11, C12, C13):
  - Indicadores separados: meses-estación (denominador real), episodios independientes
    (completos vs censurados), intensidad condicional, severidad acumulada y coincidencia mensual
  - Inferencia robusta a dependencia serial y espacial:
      * Moving Block Bootstrap multivariado (L=12 meses, B=2000 réplicas)
      * Mann-Kendall modificado por autocorrelación (Hamed & Rao, 1998)
      * Test de Pettitt para evaluar punto de cambio (2019 u otro año)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, theilslopes

BASE_DIR = Path(__file__).resolve().parents[2]
PROC_DIR = BASE_DIR / "data" / "procesado"
TABLAS_DIR = BASE_DIR / "output" / "tablas"
TABLAS_DIR.mkdir(parents=True, exist_ok=True)


def extraer_episodios(df: pd.DataFrame, col_spei: str = "spei6_pe3_lmom", umbral: float = -1.0) -> pd.DataFrame:
    """
    Detecta rachas continuas (SPEI <= umbral) en la grilla mensual continua (jun-2000..dic-2023).
    Clasifica cada episodio como completa o censurada (por bordes o NaN adyacente).
    """
    episodios = []
    for est, g in df[df["fecha"] >= "2000-06-01"].sort_values("fecha").groupby("estacion_id"):
        fechas = g["fecha"].to_numpy()
        vals = g[col_spei].to_numpy()
        region = g["region"].iloc[0]
        n = len(vals)
        i = 0
        while i < n:
            if np.isfinite(vals[i]) and vals[i] <= umbral:
                start = i
                while i + 1 < n and np.isfinite(vals[i + 1]) and vals[i + 1] <= umbral:
                    i += 1
                end = i

                cen_izq = (start == 0) or (not np.isfinite(vals[start - 1]))
                cen_der = (end == n - 1) or (not np.isfinite(vals[end + 1]))
                if cen_izq and cen_der:
                    estado = "censurada_ambos"
                elif cen_izq:
                    estado = "censurada_izq"
                elif cen_der:
                    estado = "censurada_der"
                else:
                    estado = "completa"

                tramo = vals[start : end + 1]
                episodios.append({
                    "estacion_id": est,
                    "region": region,
                    "fecha_inicio": pd.Timestamp(fechas[start]),
                    "fecha_fin": pd.Timestamp(fechas[end]),
                    "anio_inicio": pd.Timestamp(fechas[start]).year,
                    "anio_fin": pd.Timestamp(fechas[end]).year,
                    "duracion_meses": int(end - start + 1),
                    "intensidad_media": float(np.mean(tramo)),
                    "minimo_spei": float(np.min(tramo)),
                    "severidad_acumulada": float(np.sum(-tramo)),
                    "estado_censura": estado,
                    "es_completa": not (cen_izq or cen_der),
                })
            i += 1
    return pd.DataFrame(episodios)


def mann_kendall_modificado(y: np.ndarray) -> dict:
    """Test Mann-Kendall modificado por autocorrelación serial (Hamed & Rao, 1998)."""
    y = y[np.isfinite(y)]
    n = len(y)
    s = 0
    for i in range(n - 1):
        s += int(np.sum(np.sign(y[i + 1 :] - y[i])))

    _, counts = np.unique(y, return_counts=True)
    empates = np.sum(counts * (counts - 1) * (2 * counts + 5))
    var_s = (n * (n - 1) * (2 * n + 5) - empates) / 18.0

    x = np.arange(n, dtype=float)
    slope, _, _, _ = theilslopes(y, x)
    res = y - slope * x
    ranks = pd.Series(res).rank().to_numpy()
    r_bar = np.mean(ranks)
    denom = np.sum((ranks - r_bar) ** 2)

    ess_factor = 1.0
    if denom > 0:
        max_lag = min(n - 3, max(1, n // 3))
        suma_acf = 0.0
        z_crit = norm.ppf(0.975) / np.sqrt(n)
        for k in range(1, max_lag + 1):
            rk = np.sum((ranks[:-k] - r_bar) * (ranks[k:] - r_bar)) / denom
            if abs(rk) > z_crit:
                suma_acf += (n - k) * (n - k - 1) * (n - k - 2) * rk
        ess_factor = max(1.0 + (2.0 / (n * (n - 1) * (n - 2))) * suma_acf, 1.0)

    var_mod = var_s * ess_factor
    if s > 0:
        z_mk = (s - 1.0) / np.sqrt(var_s)
        z_mod = (s - 1.0) / np.sqrt(var_mod)
    elif s < 0:
        z_mk = (s + 1.0) / np.sqrt(var_s)
        z_mod = (s + 1.0) / np.sqrt(var_mod)
    else:
        z_mk, z_mod = 0.0, 0.0

    return {
        "n": n,
        "pendiente_sen": float(slope),
        "z_mk_clasico": float(z_mk),
        "p_mk_clasico": float(2 * (1 - norm.cdf(abs(z_mk)))),
        "factor_autocorr": float(ess_factor),
        "z_mk_modificado": float(z_mod),
        "p_mk_modificado": float(2 * (1 - norm.cdf(abs(z_mod)))),
    }


def pettitt_test(y: np.ndarray, fechas: np.ndarray) -> dict:
    """Test no paramétrico de Pettitt (1979) para cambio único de nivel."""
    mask = np.isfinite(y)
    y = y[mask]
    fechas = fechas[mask]
    n = len(y)
    ranks = pd.Series(y).rank().to_numpy()
    u = np.array([2.0 * np.sum(ranks[: t + 1]) - (t + 1) * (n + 1) for t in range(n - 1)])
    idx_max = int(np.argmax(np.abs(u)))
    k_stat = float(np.abs(u[idx_max]))
    p_aprox = min(float(2.0 * np.exp((-6.0 * k_stat**2) / (n**3 + n**2))), 1.0)
    return {
        "K_pettitt": k_stat,
        "indice_quiebre": idx_max,
        "fecha_quiebre": str(pd.Timestamp(fechas[idx_max]).date()),
        "p_valor_aprox": p_aprox,
        "media_antes": float(np.mean(y[: idx_max + 1])),
        "media_despues": float(np.mean(y[idx_max + 1 :])),
    }


def block_bootstrap_matriz(
    mat_spei: np.ndarray,
    mat_spi: np.ndarray,
    fechas_mes: np.ndarray,
    block_len: int = 12,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """
    Moving Block Bootstrap multivariado: remuestrea bloques de L=12 meses preservando
    simultáneamente la autocorrelación temporal y la estructura espacial entre las 18 estaciones.
    """
    rng = np.random.default_rng(seed)
    T, _ = mat_spei.shape
    anios = pd.DatetimeIndex(fechas_mes).year.to_numpy()
    n_blocks = int(np.ceil(T / block_len))
    starts_valid = np.arange(0, T - block_len + 1)

    coinc_m = np.nanmean(mat_spei <= -1.0, axis=1) * 100.0
    t_anios = np.arange(T) / 12.0
    obs_slope = float(np.polyfit(t_anios, coinc_m, 1)[0])

    mask_p1 = anios <= 2011
    mask_p2 = anios >= 2012

    def stats_p1_p2(m_sp, m_spi_b):
        v1 = m_sp[mask_p1]
        v2 = m_sp[mask_p2]
        v1 = v1[np.isfinite(v1)]
        v2 = v2[np.isfinite(v2)]
        v2_spi = m_spi_b[mask_p2]
        v2_spi = v2_spi[np.isfinite(v2_spi)]
        return (
            float(np.mean(v2 <= -1.0) * 100.0 - np.mean(v1 <= -1.0) * 100.0),
            float(np.mean(v2[v2 <= -1.0]) - np.mean(v1[v1 <= -1.0])),
            float(np.mean(v2 <= -1.0) * 100.0 - np.mean(v2_spi <= -1.0) * 100.0),
        )

    obs_dpct, obs_dint, obs_d_idx = stats_p1_p2(mat_spei, mat_spi)

    idx_p1 = np.where(mask_p1)[0]
    idx_p2 = np.where(mask_p2)[0]
    starts_p1 = np.arange(idx_p1[0], idx_p1[-1] - block_len + 2)
    starts_p2 = np.arange(idx_p2[0], idx_p2[-1] - block_len + 2)
    nb1 = int(np.ceil(len(idx_p1) / block_len))
    nb2 = int(np.ceil(len(idx_p2) / block_len))

    b_slopes, b_dpct, b_dint, b_d_idx = [], [], [], []
    for _ in range(n_boot):
        chosen = rng.choice(starts_valid, size=n_blocks, replace=True)
        idx_boot = np.concatenate([np.arange(s, s + block_len) for s in chosen])[:T]
        c_b = np.nanmean(mat_spei[idx_boot] <= -1.0, axis=1) * 100.0
        b_slopes.append(float(np.polyfit(t_anios, c_b, 1)[0]))

        c1 = rng.choice(starts_p1, size=nb1, replace=True)
        c2 = rng.choice(starts_p2, size=nb2, replace=True)
        i1 = np.concatenate([np.arange(s, s + block_len) for s in c1])[: len(idx_p1)]
        i2 = np.concatenate([np.arange(s, s + block_len) for s in c2])[: len(idx_p2)]

        v1 = mat_spei[i1][np.isfinite(mat_spei[i1])]
        v2 = mat_spei[i2][np.isfinite(mat_spei[i2])]
        v2_spi = mat_spi[i2][np.isfinite(mat_spi[i2])]

        b_dpct.append(float(np.mean(v2 <= -1.0) * 100.0 - np.mean(v1 <= -1.0) * 100.0))
        b_dint.append(float(np.mean(v2[v2 <= -1.0]) - np.mean(v1[v1 <= -1.0])))
        b_d_idx.append(float(np.mean(v2 <= -1.0) * 100.0 - np.mean(v2_spi <= -1.0) * 100.0))

    def ci95(arr):
        return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))

    return {
        "pendiente_coinc_pp_anio": (obs_slope, *ci95(b_slopes)),
        "diff_P2_P1_pct_seq": (obs_dpct, *ci95(b_dpct)),
        "diff_P2_P1_intensidad": (obs_dint, *ci95(b_dint)),
        "diff_P2_SPEI_vs_SPI_pct": (obs_d_idx, *ci95(b_d_idx)),
    }


def main() -> None:
    print("=" * 72)
    print("ETAPA 3: MÉTRICAS NO REDUNDANTES E INFERENCIA (C09-C13)")
    print("=" * 72)

    df = pd.read_csv(PROC_DIR / "spei6_recalculado.csv", parse_dates=["fecha"])
    col = "spei6_pe3_lmom"

    df_val = df[df["fecha"] >= "2000-06-01"].copy()
    df_val["anio"] = df_val["fecha"].dt.year

    # 1. Tabla anual con denominadores reales, episodios e intensidad (C09 + C12)
    episodios = extraer_episodios(df, col_spei=col, umbral=-1.0)
    episodios.to_csv(TABLAS_DIR / "episodios_sequia_detalle.csv", index=False)

    ep_por_anio = (
        episodios.groupby("anio_inicio")
        .agg(
            episodios_iniciados=("duracion_meses", "size"),
            duracion_media_iniciados=("duracion_meses", "mean"),
            severidad_media_iniciados=("severidad_acumulada", "mean"),
        )
        .reset_index()
        .rename(columns={"anio_inicio": "anio"})
    )

    rows_anual = []
    for anio, g in df_val.groupby("anio"):
        v = g[col].dropna()
        seq = v[v <= -1.0]
        sev = v[v <= -1.5]
        ext = v[v <= -2.0]
        min_idx = v.idxmin() if len(v) > 0 else None
        rows_anual.append({
            "anio": int(anio),
            "meses_estacion_validos": int(len(v)),
            "meses_estacion_teoricos": int(len(g)),
            "n_seq_le_-1": int(len(seq)),
            "pct_seq_le_-1": float(len(seq) / len(v) * 100.0) if len(v) else np.nan,
            "n_sev_le_-1.5": int(len(sev)),
            "pct_sev_le_-1.5": float(len(sev) / len(v) * 100.0) if len(v) else np.nan,
            "n_ext_le_-2": int(len(ext)),
            "pct_ext_le_-2": float(len(ext) / len(v) * 100.0) if len(v) else np.nan,
            "intensidad_media_seq": float(seq.mean()) if len(seq) else np.nan,
            "minimo_spei6": float(v.min()) if len(v) else np.nan,
            "est_minimo": str(g.loc[min_idx, "estacion_id"]) if min_idx is not None else "",
            "mes_minimo": int(g.loc[min_idx, "fecha"].month) if min_idx is not None else np.nan,
        })
    tabla_anual = pd.DataFrame(rows_anual).merge(ep_por_anio, on="anio", how="left")
    tabla_anual["episodios_iniciados"] = tabla_anual["episodios_iniciados"].fillna(0).astype(int)
    tabla_anual.to_csv(TABLAS_DIR / "tabla_c09_c12_resumen_anual.csv", index=False)

    print("\n[1] Resumen anual con denominadores reales, meses-estación, episodios e intensidad (C09, C12):")
    cols_print = [
        "anio", "meses_estacion_validos", "n_seq_le_-1", "pct_seq_le_-1",
        "n_sev_le_-1.5", "n_ext_le_-2", "episodios_iniciados", "intensidad_media_seq", "minimo_spei6", "est_minimo"
    ]
    print(tabla_anual[cols_print].to_string(index=False, float_format=lambda x: f"{x:6.2f}"))

    # 2. Coincidencia mensual entre estaciones (C10)
    coinc_m = (
        df_val.groupby("fecha")
        .agg(
            n_est_validas=(col, lambda s: int(s.notna().sum())),
            n_seq=(col, lambda s: int((s <= -1.0).sum())),
            n_sev=(col, lambda s: int((s <= -1.5).sum())),
            n_ext=(col, lambda s: int((s <= -2.0).sum())),
        )
        .reset_index()
    )
    coinc_m["pct_est_seq"] = coinc_m["n_seq"] / coinc_m["n_est_validas"] * 100.0
    coinc_m["pct_est_sev"] = coinc_m["n_sev"] / coinc_m["n_est_validas"] * 100.0
    coinc_m.to_csv(TABLAS_DIR / "serie_c10_coincidencia_mensual.csv", index=False)

    print("\n[2] Top 10 meses con mayor coincidencia simultánea de estaciones en sequía (C10):")
    print(
        coinc_m.sort_values("pct_est_seq", ascending=False)
        .head(10)[["fecha", "n_est_validas", "n_seq", "pct_est_seq", "n_sev", "pct_est_sev"]]
        .to_string(index=False, float_format=lambda x: f"{x:5.1f}")
    )

    reg_res = (
        df_val.dropna(subset=[col])
        .assign(en_seq=lambda d: d[col] <= -1.0, en_sev=lambda d: d[col] <= -1.5)
        .groupby("region")
        .agg(
            n_obs=(col, "size"),
            pct_seq=("en_seq", lambda s: s.mean() * 100.0),
            pct_sev=("en_sev", lambda s: s.mean() * 100.0),
            intensidad_seq=(col, lambda s: s[s <= -1.0].mean()),
            minimo=(col, "min"),
        )
        .reset_index()
    )
    print("\n[2b] Resumen descriptivo por región (C10 - Oriental n=14 vs Occidental n=4):")
    print(reg_res.to_string(index=False, float_format=lambda x: f"{x:6.2f}"))

    # 3. Análisis de episodios / rachas continuas (C11)
    print("\n[3] Análisis de episodios/rachas continuas (SPEI-6 <= -1.0) (C11):")
    print(f"    - Total episodios detectados: {len(episodios)}")
    print("    - Desglose por estado de censura:")
    print(episodios["estado_censura"].value_counts().to_string())

    cruzan = episodios[(episodios["anio_inicio"] <= 2011) & (episodios["anio_fin"] >= 2012)]
    print(f"    - Episodios que cruzan el límite 2011/2012: {len(cruzan)}")

    def resumir_ep(sub_ep, nombre):
        q25, med, q75 = np.percentile(sub_ep["duracion_meses"], [25, 50, 75])
        return {
            "grupo": nombre,
            "n_ep": int(len(sub_ep)),
            "media_dur": float(sub_ep["duracion_meses"].mean()),
            "mediana_dur": float(med),
            "iqr_dur": float(q75 - q25),
            "q25_q75": f"{q25:.1f}-{q75:.1f}",
            "max_dur": int(sub_ep["duracion_meses"].max()),
            "sev_media": float(sub_ep["severidad_acumulada"].mean()),
        }

    ep_comp = episodios[episodios["es_completa"]].copy()
    df_rachas = pd.DataFrame([
        resumir_ep(episodios, "Todos los episodios (2000-2023)"),
        resumir_ep(ep_comp, "Solo episodios completos (sin censura)"),
        resumir_ep(episodios[episodios["anio_inicio"] <= 2011], "P1 por fecha inicio (2000-2011, todos)"),
        resumir_ep(episodios[episodios["anio_inicio"] >= 2012], "P2 por fecha inicio (2012-2023, todos)"),
        resumir_ep(ep_comp[ep_comp["anio_inicio"] <= 2011], "P1 por fecha inicio (completos)"),
        resumir_ep(ep_comp[ep_comp["anio_inicio"] >= 2012], "P2 por fecha inicio (completos)"),
        resumir_ep(episodios[episodios["anio_fin"] <= 2011], "P1 estrictamente contenidos (fin<=2011)"),
        resumir_ep(episodios[episodios["anio_inicio"] >= 2012], "P2 estrictamente contenidos (ini>=2012)"),
    ])
    print("\n    Resumen comparativo de duración y severidad de episodios:")
    print(df_rachas.to_string(index=False, float_format=lambda x: f"{x:6.2f}"))
    df_rachas.to_csv(TABLAS_DIR / "tabla_c11_resumen_episodios.csv", index=False)

    print("\n    Top 10 episodios de mayor duración:")
    print(
        episodios.sort_values(["duracion_meses", "severidad_acumulada"], ascending=False)
        .head(10)[["estacion_id", "fecha_inicio", "fecha_fin", "duracion_meses", "severidad_acumulada", "minimo_spei", "estado_censura"]]
        .to_string(index=False, float_format=lambda x: f"{x:6.2f}")
    )

    # 4. Inferencia temporal y punto de cambio (C13)
    print("\n[4] Inferencia temporal y punto de cambio (C13):")
    anual_23 = tabla_anual[tabla_anual["anio"] >= 2001]
    mk_anual = mann_kendall_modificado(anual_23["pct_seq_le_-1"].to_numpy())
    mk_mensual = mann_kendall_modificado(coinc_m["pct_est_seq"].to_numpy())
    pt_mensual = pettitt_test(coinc_m["pct_est_seq"].to_numpy(), coinc_m["fecha"].to_numpy())
    pt_anual = pettitt_test(
        anual_23["pct_seq_le_-1"].to_numpy(),
        pd.to_datetime(anual_23["anio"].astype(str) + "-01-01").to_numpy(),
    )

    print("    - MK modificado sobre % anual (2001-2023, n=23):")
    print(f"      Sen={mk_anual['pendiente_sen']:+.3f} pp/año | Z_clásico={mk_anual['z_mk_clasico']:.2f} (p={mk_anual['p_mk_clasico']:.4f}) | factor_ACF={mk_anual['factor_autocorr']:.2f} | Z_mod={mk_anual['z_mk_modificado']:.2f} (p={mk_anual['p_mk_modificado']:.4f})")
    print("    - MK modificado sobre % coincidencia mensual (jun-2000..dic-2023, n=283):")
    print(f"      Sen={mk_mensual['pendiente_sen']*12:+.3f} pp/año | Z_clásico={mk_mensual['z_mk_clasico']:.2f} (p={mk_mensual['p_mk_clasico']:.4f}) | factor_ACF={mk_mensual['factor_autocorr']:.2f} | Z_mod={mk_mensual['z_mk_modificado']:.2f} (p={mk_mensual['p_mk_modificado']:.4f})")
    print(f"    - Test de Pettitt (mensual): quiebre en {pt_mensual['fecha_quiebre']} (K={pt_mensual['K_pettitt']:.0f}, p={pt_mensual['p_valor_aprox']:.4f}, media antes={pt_mensual['media_antes']:.1f}% -> después={pt_mensual['media_despues']:.1f}%)")
    print(f"    - Test de Pettitt (anual 2001-2023): quiebre en {pt_anual['fecha_quiebre'][:4]} (K={pt_anual['K_pettitt']:.0f}, p={pt_anual['p_valor_aprox']:.4f}, media antes={pt_anual['media_antes']:.1f}% -> después={pt_anual['media_despues']:.1f}%)")

    mat_spei = df_val.pivot(index="fecha", columns="estacion_id", values="spei6_pe3_lmom").sort_index()
    mat_spi = df_val.pivot(index="fecha", columns="estacion_id", values="spi6_gamma").sort_index()
    boot_res = block_bootstrap_matriz(
        mat_spei.to_numpy(),
        mat_spi.to_numpy(),
        mat_spei.index.to_numpy(),
        block_len=12,
        n_boot=2000,
        seed=42,
    )

    print("\n    - Moving Block Bootstrap multivariado (L=12 meses, B=2,000):")
    boot_rows = []
    for k, (est_val, lo, hi) in boot_res.items():
        print(f"      * {k:28s}: {est_val:+.3f}  [IC 95%: {lo:+.3f}, {hi:+.3f}]")
        boot_rows.append({"contraste": k, "estimacion": est_val, "ic95_inf": lo, "ic95_sup": hi})
    pd.DataFrame(boot_rows).to_csv(TABLAS_DIR / "tabla_c13_inferencia_bootstrap.csv", index=False)

    rng = np.random.default_rng(42)
    ep_p1 = episodios[episodios["anio_inicio"] <= 2011]["duracion_meses"].to_numpy()
    ep_p2 = episodios[episodios["anio_inicio"] >= 2012]["duracion_meses"].to_numpy()
    anios_p1 = sorted(episodios[episodios["anio_inicio"] <= 2011]["anio_inicio"].unique())
    anios_p2 = sorted(episodios[episodios["anio_inicio"] >= 2012]["anio_inicio"].unique())
    grupos_ep1 = {a: episodios[episodios["anio_inicio"] == a]["duracion_meses"].to_numpy() for a in anios_p1}
    grupos_ep2 = {a: episodios[episodios["anio_inicio"] == a]["duracion_meses"].to_numpy() for a in anios_p2}
    diffs_dur = []
    for _ in range(2000):
        s1 = np.concatenate([grupos_ep1[a] for a in rng.choice(anios_p1, size=len(anios_p1), replace=True)])
        s2 = np.concatenate([grupos_ep2[a] for a in rng.choice(anios_p2, size=len(anios_p2), replace=True)])
        diffs_dur.append(np.mean(s2) - np.mean(s1))
    obs_ddur = float(np.mean(ep_p2) - np.mean(ep_p1))
    ci_ddur = np.percentile(diffs_dur, [2.5, 97.5])
    print(f"      * {'diff_P2_P1_duracion_media_ep':28s}: {obs_ddur:+.3f} meses [IC 95% cluster-año: {ci_ddur[0]:+.3f}, {ci_ddur[1]:+.3f}]")

    print("\nTablas exportadas en output/tablas/.")


if __name__ == "__main__":
    main()
