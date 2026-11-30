"""
05_figuras_publicacion.py
Genera las 5 figuras principales (C16) y 2 suplementarias en output/figuras/ (.pdf y .png 300 dpi).
"""

import json
from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
CRUDO_DIR = BASE_DIR / "data" / "crudo"
PROC_DIR = BASE_DIR / "data" / "procesado"
TABLAS_DIR = BASE_DIR / "output" / "tablas"
FIG_DIR = BASE_DIR / "output" / "figuras"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Estilo tipográfico limpio para revista científica
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})


def guardar_figura(fig: plt.Figure, nombre_base: str) -> None:
    fig.savefig(FIG_DIR / f"{nombre_base}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{nombre_base}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Guardada: {nombre_base}.pdf / .png")


def cargar_poligonos_geojson(ruta: Path) -> list[np.ndarray]:
    """Lee polígonos de un archivo GeoJSON usando solo librería estándar json."""
    with open(ruta, "r", encoding="utf-8") as f:
        gj = json.load(f)
    polys = []
    geoms = []
    if gj.get("type") == "FeatureCollection":
        geoms = [feat["geometry"] for feat in gj.get("features", [])]
    elif gj.get("type") == "Feature":
        geoms = [gj["geometry"]]
    else:
        geoms = [gj]

    for g in geoms:
        if not g:
            continue
        gtype = g.get("type")
        coords = g.get("coordinates", [])
        if gtype == "Polygon":
            polys.append(np.array(coords[0]))
        elif gtype == "MultiPolygon":
            for p in coords:
                polys.append(np.array(p[0]))
    return polys


def fig1_mapa(df_val: pd.DataFrame, meta: pd.DataFrame) -> None:
    cob = (
        df_val.groupby("estacion_id")["spei6_pe3_lmom"]
        .apply(lambda s: s.notna().mean() * 100.0)
        .rename("pct_cob")
        .reset_index()
    )
    m = meta.merge(cob, on="estacion_id")

    fig, ax = plt.subplots(figsize=(6.8, 7.2))

    # Si existe un GeoJSON de límites en data/crudo/, dibujarlo de fondo
    geo_cands = list(CRUDO_DIR.glob("*.geojson"))
    if geo_cands:
        polys = cargar_poligonos_geojson(geo_cands[0])
        patches = [Polygon(p, closed=True) for p in polys]
        pc = PatchCollection(patches, facecolor="#f4f5f7", edgecolor="#4a5568", linewidth=1.0, zorder=1)
        ax.add_collection(pc)
    else:
        ax.set_facecolor("#fafafa")
        print("  [Aviso Fig 1] No se halló .geojson en data/crudo/; se genera grilla de coordenadas limpia.")

    colores = {"Occidental": "#d95f02", "Oriental": "#1b6ca8"}
    for reg, grp in m.groupby("region"):
        ax.scatter(
            grp["longitud"], grp["latitud"],
            s=grp["pct_cob"] * 1.4,
            c=colores.get(reg, "gray"),
            edgecolors="black", linewidths=0.7,
            alpha=0.9, zorder=3,
            label=f"Región {reg} (n={len(grp)})",
        )

    # Desplazamientos manuales suaves para evitar solape de etiquetas cercanas
    offsets = {
        "COVIE": (-0.42, 0.12), "VILL": (0.14, -0.16), "CAAZ": (0.14, -0.05),
        "LUQUE": (-0.52, -0.14), "SPED": (0.14, 0.04), "CONC": (-0.48, 0.08),
        "ENCAR": (-0.45, -0.20), "CMEZA": (0.14, 0.04), "SJBA": (-0.45, -0.12),
    }
    for _, r in m.iterrows():
        dx, dy = offsets.get(r["estacion_id"], (0.13, 0.06))
        ax.text(
            r["longitud"] + dx, r["latitud"] + dy,
            f"{r['estacion_id']} ({r['pct_cob']:.0f}%)",
            fontsize=7.5, fontweight="semibold", color="#1a202c", zorder=4,
        )

    ax.set_xlim(-63.0, -53.5)
    ax.set_ylim(-28.0, -19.0)
    ax.set_xlabel("Longitud (°)")
    ax.set_ylabel("Latitud (°)")
    ax.set_title("Red de 18 estaciones oficiales y cobertura efectiva de SPEI-6 (jun 2000–dic 2023)")
    ax.grid(True, linestyle="--", alpha=0.4, zorder=0)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9)
    guardar_figura(fig, "fig1_mapa_estaciones")


def fig2_matriz(df_val: pd.DataFrame, meta: pd.DataFrame) -> None:
    orden_meta = meta.sort_values(["region", "latitud"], ascending=[False, False])["estacion_id"].tolist()
    piv = df_val.pivot(index="estacion_id", columns="fecha", values="spei6_pe3_lmom").reindex(orden_meta)

    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad(color="#e2e8f0")  # NaNs visibles en gris claro

    data_mat = np.ma.masked_invalid(piv.to_numpy())
    im = ax.imshow(data_mat, aspect="auto", cmap=cmap, vmin=-3.0, vmax=3.0, interpolation="nearest")

    # Separador entre Oriental (14) y Occidental (4) -> según orden_meta: Occidental primero (0..3)
    n_occ = int((meta["region"] == "Occidental").sum())
    ax.axhline(n_occ - 0.5, color="black", linewidth=1.4, linestyle="-")

    ax.set_yticks(np.arange(len(orden_meta)))
    ax.set_yticklabels(orden_meta, fontsize=8)

    fechas = piv.columns
    anios_pos = [i for i, f in enumerate(fechas) if f.month == 1 and f.year % 2 == 1]
    anios_lbl = [str(fechas[i].year) for i in anios_pos]
    ax.set_xticks(anios_pos)
    ax.set_xticklabels(anios_lbl)

    cbar = fig.colorbar(im, ax=ax, pad=0.02, extend="both")
    cbar.set_label("SPEI-6 (PE3 L-momentos)")

    na_patch = mpatches.Patch(color="#e2e8f0", label="Sin ventana válida (NaN)")
    ax.legend(handles=[na_patch], loc="lower left", fontsize=8, frameon=True)

    ax.set_title("Evolución estación–mes del índice SPEI-6 (jun 2000–dic 2023; Occidental arriba, Oriental abajo)")
    ax.set_xlabel("Año")
    ax.set_ylabel("Estación (Norte a Sur por región)")
    guardar_figura(fig, "fig2_matriz_estacion_tiempo")


def fig3_anual(tabla_anual: pd.DataFrame) -> None:
    anios = tabla_anual["anio"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.0), sharex=True, gridspec_kw={"height_ratios": [1.15, 1.0]})

    # Panel A: % meses-estación en sequía y episodios iniciados
    w = 0.72
    p_mod = tabla_anual["pct_seq_le_-1"].to_numpy()
    p_sev = tabla_anual["pct_sev_le_-1.5"].to_numpy()
    p_ext = tabla_anual["pct_ext_le_-2"].to_numpy()

    ax1.bar(anios, p_mod, width=w, color="#f6ad55", label="Moderada o mayor (≤ −1.0)")
    ax1.bar(anios, p_sev, width=w, color="#e53e3e", label="Severa o mayor (≤ −1.5)")
    ax1.bar(anios, p_ext, width=w, color="#742a2a", label="Extrema (≤ −2.0)")

    for x, y, den in zip(anios, p_mod, tabla_anual["meses_estacion_validos"]):
        ax1.text(x, y + 1.0, f"{int(den)}", ha="center", va="bottom", fontsize=6.8, color="#4a5568", rotation=90)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(anios, tabla_anual["episodios_iniciados"], color="#1a365d", marker="o", ms=4.5, lw=1.4, label="Episodios iniciados (eje der.)")
    ax1_r.set_ylabel("Episodios iniciados (n)", color="#1a365d")
    ax1_r.tick_params(axis="y", colors="#1a365d")
    ax1_r.set_ylim(0, 28)

    ax1.set_ylim(0, 60)
    ax1.set_ylabel("% meses-estación válidos")
    ax1.set_title("(a) Proporción anual de meses-estación en sequía (con denominador válido anotado) y episodios iniciados")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, frameon=True)

    # Panel B: Intensidad media condicional y mínimo anual
    ax2.plot(anios, tabla_anual["intensidad_media_seq"], color="#dd6b20", marker="o", lw=1.8, label="Intensidad media condicional (SPEI-6 ≤ −1.0)")
    ax2.plot(anios, tabla_anual["minimo_spei6"], color="#9b2c2c", marker="x", ls=":", lw=1.3, label="Mínimo puntual anual (recorte máx. en −4.75)")
    ax2.axhline(-1.427, xmin=0.02, xmax=0.49, color="#2b6cb0", ls="--", lw=1.2, label="Media P1 (2000–2011): −1.43")
    ax2.axhline(-1.583, xmin=0.51, xmax=0.98, color="#822727", ls="--", lw=1.2, label="Media P2 (2012–2023): −1.58 (IC95% diff: [−0.23, −0.04])")

    ax2.set_ylim(-5.1, -0.8)
    ax2.set_xticks(anios)
    ax2.set_xticklabels([str(a) for a in anios], rotation=45)
    ax2.set_ylabel("Valor del SPEI-6 (adimensional)")
    ax2.set_xlabel("Año")
    ax2.set_title("(b) Intensidad media condicional durante meses en sequía y mínimo anual en la red")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower left", ncol=2, frameon=True)

    fig.tight_layout()
    guardar_figura(fig, "fig3_evolucion_anual")


def fig4_rachas(episodios: pd.DataFrame) -> None:
    p1 = episodios[episodios["anio_inicio"] <= 2011]["duracion_meses"]
    p2 = episodios[episodios["anio_inicio"] >= 2012]["duracion_meses"]
    max_d = int(episodios["duracion_meses"].max())
    durs = np.arange(1, max_d + 1)

    c1 = np.array([(p1 == d).sum() for d in durs])
    c2 = np.array([(p2 == d).sum() for d in durs])

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    w = 0.38
    ax.bar(durs - w / 2, c1, width=w, color="#4299e1", edgecolor="#2b6cb0", label=f"2000–2011 (n={len(p1)}, med=2.0, RIC=2.0, media=2.52)")
    ax.bar(durs + w / 2, c2, width=w, color="#f56565", edgecolor="#c53030", label=f"2012–2023 (n={len(p2)}, med=2.0, RIC=3.0, media=2.80)")

    for x, v1, v2 in zip(durs, c1, c2):
        if v1 > 0:
            ax.text(x - w / 2, v1 + 0.6, str(v1), ha="center", va="bottom", fontsize=7.2, color="#2b6cb0")
        if v2 > 0:
            ax.text(x + w / 2, v2 + 0.6, str(v2), ha="center", va="bottom", fontsize=7.2, color="#c53030")

    ax.set_xticks(durs)
    ax.set_xlabel("Duración continua del episodio (meses con SPEI-6 ≤ −1.0)")
    ax.set_ylabel("Número de episodios")
    ax.set_ylim(0, max(c1.max(), c2.max()) + 8)
    ax.set_title("Distribución discreta completa de duración de episodios de sequía por subperíodo")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right", frameon=True)
    guardar_figura(fig, "fig4_duracion_episodios")


def fig5_coincidencia_y_spi(df_val: pd.DataFrame, coinc_m: pd.DataFrame) -> None:
    spi_m = (
        df_val.groupby("fecha")
        .agg(
            n_val=("spi6_gamma", lambda s: int(s.notna().sum())),
            n_seq_spi=("spi6_gamma", lambda s: int((s <= -1.0).sum())),
        )
        .reset_index()
    )
    spi_m["pct_spi"] = spi_m["n_seq_spi"] / spi_m["n_val"] * 100.0
    m = coinc_m.merge(spi_m[["fecha", "pct_spi"]], on="fecha")
    m["diff_spei_spi"] = m["pct_est_seq"] - m["pct_spi"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.0, 6.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]})

    ax1.fill_between(m["fecha"], m["pct_est_seq"], color="#ed8936", alpha=0.35, label="SPEI-6 ≤ −1.0 (% estaciones válidas)")
    ax1.plot(m["fecha"], m["pct_est_seq"], color="#c05621", lw=1.2)
    ax1.fill_between(m["fecha"], m["pct_est_sev"], color="#c53030", alpha=0.55, label="SPEI-6 ≤ −1.5 (% estaciones válidas)")

    # Destacar los dos picos históricos
    for f_str, txt in [("2019-11-01", "Nov 2019\n(83.3%)"), ("2020-07-01", "Jul 2020\n(77.8%)")]:
        row = m[m["fecha"] == f_str].iloc[0]
        ax1.annotate(
            txt, xy=(row["fecha"], row["pct_est_seq"]),
            xytext=(row["fecha"] - pd.Timedelta(days=480), row["pct_est_seq"] - 8),
            arrowprops=dict(arrowstyle="->", color="#2d3748", lw=0.9),
            fontsize=8, fontweight="bold", color="#2d3748",
        )

    ax1.set_ylim(0, 95)
    ax1.set_ylabel("% estaciones simultáneas")
    ax1.set_title("(a) Coincidencia mensual de estaciones en sequía (jun 2000–dic 2023)")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper left", frameon=True)

    pos = m["diff_spei_spi"] >= 0
    ax2.bar(m.loc[pos, "fecha"], m.loc[pos, "diff_spei_spi"], width=28, color="#e53e3e", alpha=0.75, label="SPEI-6 > SPI-6 (mayor déficit con ETP)")
    ax2.bar(m.loc[~pos, "fecha"], m.loc[~pos, "diff_spei_spi"], width=28, color="#3182ce", alpha=0.75, label="SPEI-6 < SPI-6")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_ylabel("Diferencia (pp)")
    ax2.set_xlabel("Fecha")
    ax2.set_title("(b) Diferencia mensual en coincidencia de sequía: SPEI-6 menos SPI-6 (puntos porcentuales)")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", ncol=2, frameon=True)
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    guardar_figura(fig, "fig5_coincidencia_mensual_y_spi")


def figs_suplementarias(df_val: pd.DataFrame, sens_df: pd.DataFrame) -> None:
    # Fig S1: Estacionalidad mensual calibrada (resolución visual C05)
    df_val = df_val.copy()
    df_val["mes"] = df_val["fecha"].dt.month
    grupos = [df_val.loc[df_val["mes"] == m, "spei6_pe3_lmom"].dropna().to_numpy() for m in range(1, 13)]
    nombres_mes = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    bp = ax.boxplot(grupos, tick_labels=nombres_mes, patch_artist=True, flierprops=dict(marker="o", markersize=3, alpha=0.45))
    for patch in bp["boxes"]:
        patch.set_facecolor("#cbd5e0")
        patch.set_edgecolor("#4a5568")
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.4)

    ax.axhline(0.0, color="#718096", ls="-", lw=0.9, label="Neutralidad (0.0)")
    ax.axhline(-1.0, color="#dd6b20", ls="--", lw=1.0, label="Sequía moderada (≤ −1.0)")
    ax.axhline(-1.5, color="#e53e3e", ls="--", lw=1.0, label="Sequía severa (≤ −1.5)")
    ax.set_ylabel("SPEI-6 (estandarizado por mes calendario)")
    ax.set_xlabel("Mes calendario")
    ax.set_title("Suplementaria S1: Distribución mensual del SPEI-6 calibrado por mes calendario (medianas ≈ 0)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)
    guardar_figura(fig, "figS1_estacionalidad_mensual")

    # Fig S2: Comparación de sensibilidad entre variantes (C01, C07, C08)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    y_pos = np.arange(len(sens_df))
    h = 0.25
    ax.barh(y_pos - h, sens_df["pct_seq_2000_2011"], height=h, color="#63b3ed", label="2000–2011 (%)")
    ax.barh(y_pos, sens_df["pct_seq_2012_2023"], height=h, color="#f6ad55", label="2012–2023 (%)")
    ax.barh(y_pos + h, sens_df["pct_seq_2020"], height=h, color="#e53e3e", label="Año 2020 (%)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(sens_df["variante"])
    ax.invert_yaxis()
    ax.set_xlabel("% de meses-estación en sequía (≤ −1.0)")
    ax.set_title("Suplementaria S2: Sensibilidad de la frecuencia de sequía según decisiones metodológicas")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)
    guardar_figura(fig, "figS2_sensibilidad_variantes")


def main() -> None:
    print("Generando figuras de publicación en output/figuras/...")
    df = pd.read_csv(PROC_DIR / "spei6_recalculado.csv", parse_dates=["fecha"])
    meta = pd.read_csv(PROC_DIR / "metadata_estaciones_finales.csv")
    tabla_anual = pd.read_csv(TABLAS_DIR / "tabla_c09_c12_resumen_anual.csv")
    episodios = pd.read_csv(TABLAS_DIR / "episodios_sequia_detalle.csv")
    coinc_m = pd.read_csv(TABLAS_DIR / "serie_c10_coincidencia_mensual.csv", parse_dates=["fecha"])
    sens_df = pd.read_csv(TABLAS_DIR / "tabla_c01_c08_sensibilidad_indices.csv")

    df_val = df[df["fecha"] >= "2000-06-01"].copy()

    fig1_mapa(df_val, meta)
    fig2_matriz(df_val, meta)
    fig3_anual(tabla_anual)
    fig4_rachas(episodios)
    fig5_coincidencia_y_spi(df_val, coinc_m)
    figs_suplementarias(df_val, sens_df)
    print("Listo. Todas las figuras (.pdf y .png) fueron exportadas.")


if __name__ == "__main__":
    main()