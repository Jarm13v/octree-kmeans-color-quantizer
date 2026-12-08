# Compresión de Imágenes mediante Cuantización de Color Optimizada

Proyecto de procesamiento digital de imágenes y análisis de algoritmos enfocado en reducir el peso de archivos visuales sin sacrificar fidelidad perceptual, evolucionando desde un enfoque de fuerza bruta \(O(N \cdot K)\) hacia estructuras de datos espaciales \(O(N + M \log K)\) y almacenamiento indexado de 8 bits.

![Dashboard de Validación](output/validacion_proyecto_kmeans.png)

---

## El Problema y la Evolución Técnica

El objetivo inicial fue comprimir imágenes agrupando sus colores dominantes mediante clustering (**K-Means**). Sin embargo, al escalar la paleta a **256 colores (`K=256`)** para conservar degradados y detalle visual, el cálculo tradicional por fuerza bruta generó un cuello de botella severo en memoria RAM (matrices de *broadcasting* N × K × 3) y tiempos de ejecución.

Para resolverlo, el proyecto evolucionó en tres etapas documentadas en `src/`:

1. **Línea Base (`01_kmeans_tradicional.py`):** Implementación con inicialización aleatoria y búsqueda lineal \(O(N \cdot K)\). Obligaba a reducir la paleta a `K=16` o `K=32` para evitar desbordamientos de memoria, provocando pérdida notable de calidad visual.
2. **Optimización Espacial (`02_kmeans_kdtree.py`):** Incorporación de inicialización dispersa **K-Means++** con memoria O(N), actualización vectorizada mediante `np.bincount` y búsqueda de vecinos más cercanos con **KD-Tree** (`scipy.spatial.cKDTree`) en paralelo, reduciendo la asignación a \(O(N \log K)\).
3. **Pipeline Completo e Indexación (`03_pipeline_completo.py`):** Pre-procesamiento mediante un **Octree vectorizado por desplazamientos de bits**, agrupando millones de píxeles en M celdas ponderadas antes del clustering, seguido de exportación en **Modo Paleta Indexada de 8 bits (`mode='P'`)** para reducir drásticamente el peso en disco de archivos `.png`.

---

## Análisis del Dashboard de Validación

El script `04_generar_graficos.py` ejecuta pruebas automatizadas de escalabilidad (desde `300x300` hasta `2200x2200` píxeles) y mide la fidelidad perceptual mediante **MSE** y **PSNR (dB)**:

* **Panel Izquierdo — Escalabilidad Computacional:** Compara el crecimiento cuadrático/lineal pesado de la fuerza bruta (detenida en 1 MP para evitar saturación de RAM) frente al comportamiento casi plano de **Octree + K-Means++ + KD-Tree** al escalar hasta casi 5 megapíxeles.
* **Panel Derecho — Distribución en el Cubo RGB:** Proyección tridimensional (0..255) de una muestra de píxeles originales junto a los K centroides finales, verificando cómo la paleta cubre las zonas de mayor densidad cromática.

---

## Comparativa Visual (Original vs. Comprimida)

| Imagen Original (`input/`) | Resultado Cuantizado Indexado (`output/`) |
| :---: | :---: |
| ![Original](input/lobostudio-hamburg-75377.png) | ![Comprimida](output/resultado_pipeline_completo.png) |

---

## Estructura del Proyecto

```text
color-quantization-compression/
├── input/                                  # Imágenes originales de prueba
│   └── lobostudio-hamburg-75377.png
├── output/                                 # Resultados comprimidos y dashboard de validación
│   ├── resultado_pipeline_completo.png
│   └── validacion_proyecto_kmeans.png
├── src/                                    # Código fuente modular por evolución algorítmica
│   ├── 01_kmeans_tradicional.py
│   ├── 02_kmeans_kdtree.py
│   ├── 03_pipeline_completo.py
│   └── 04_generar_graficos.py
├── .gitignore                              # Exclusión de entorno virtual y caché
├── requirements.txt                        # Dependencias (NumPy, Pillow, SciPy, Matplotlib)
└── README.md                               # Documentación técnica y benchmarks
```

---

## Requisitos e Instalación

1. **Clonar el repositorio:**
   ```bash
   git clone [https://github.com](https://github.com/Jarm13v/octree-kmeans-color-quantizer.git)
   cd color-quantization-compression
   ```

2. **Crear y activar el entorno virtual:**
   ```bash
   python -m venv venv
   # En Windows:
   .\venv\Scripts\activate
   # En Linux/Mac:
   source venv/bin/activate
   ```

3. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Ejecución

Todos los scripts resuelven sus rutas de forma dinámica respecto a la raíz del proyecto, por lo que pueden ejecutarse desde cualquier directorio:

```bash
# 1. Ejecutar el pipeline optimizado completo (K=256, salida PNG indexada)
python src/03_pipeline_completo.py

# 2. Ejecutar el benchmark de escalabilidad, cálculo PSNR y dashboard 3D
python src/04_generar_graficos.py
```

---

## Estado del Proyecto y Próximos Pasos
*Proyecto académico desarrollado como parte de mi aprendizaje en procesamiento digital de imágenes, estructuras de datos espaciales y optimización numérica en Python.*
- [ ] Unificar los scripts en una interfaz por línea de comandos (CLI) con `argparse` (`--input`, `--k`, `--profundidad`).
- [ ] Incorporar soporte para análisis batch sobre múltiples imágenes y exportación de reportes CSV con métricas PSNR/SSIM y tasa de compresión (%).
