# Variabilidad y persistencia de las sequías en Paraguay durante 2000–2023 mediante el índice SPEI-6

Repositorio oficial del código fuente, flujo de procesamiento reproducible y archivos fuente en LaTeX del artículo:

> **Vargas Ojeda, H. J.** (2026). *Variabilidad y persistencia de las sequías en Paraguay durante 2000–2023 mediante el índice SPEI-6*. Departamento de Estadística, Facultad de Ciencias Exactas y Naturales (FACEN), Universidad Nacional de Asunción.

*(Versión fija asociada al envío / revisión: etiqueta `v1.0-submission` en Git).*

---

## 1. Descripción del proyecto

Este proyecto construye y audita una base climática diaria y mensual para **18 estaciones terrestres oficiales** del Paraguay (2000–2023), calcula el Índice de Precipitación-Evapotranspiración Estandarizado a escala de 6 meses (**SPEI-6**) calibrado por estación y mes calendario, evalúa la sensibilidad ante decisiones metodológicas y caracteriza la frecuencia, intensidad condicional, persistencia (análisis de episodios) y coincidencia mensual entre estaciones considerando la dependencia serial y espacial.

---

## 2. Estructura del repositorio

```text
variabilidad-sequia-paraguay/
├── data/
│   ├── crudo/              # Datos primarios DMH (ver Sección 6 sobre restricciones) y contorno geoBoundaries
│   └── procesado/          # Paneles diarios/mensuales depurados, metadatos y series SPEI-6/SPI-6
├── output/
│   ├── figuras/            # Figuras principales (fig1–fig5) y suplementarias (figS1–figS2) en .pdf y .png
│   └── tablas/             # Tablas CSV de QC, validación hold-out, cobertura, sensibilidad e inferencia
├── redaccion/
│   ├── secciones/          # Secciones modulares (01_introduccion.tex ... 05_conclusiones.tex)
│   ├── articulo.tex        # Manuscrito principal
│   ├── suplemento.tex      # Material Suplementario (Tablas S1–S6, Figuras S1–S2)
│   └── bibliography.bib    # Bibliografía depurada
├── src/
│   ├── analisis/           # Scripts numerados del pipeline (01 a 05)
│   └── utilidades/         # Módulos auxiliares
├── .gitignore
├── README.md
└── requirements.txt        # Versiones exactas de paquetes Python
