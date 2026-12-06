import numpy as np
import time
import matplotlib.pyplot as plt
from PIL import Image
from scipy.spatial import cKDTree
from pathlib import Path

# =====================================================================
# 1. NÚCLEO ALGORÍTMICO (Consolidación de tus fases anteriores)
# =====================================================================

def cargar_imagen(ruta):
    img = Image.open(ruta).convert('RGB')
    matriz_pixeles = np.array(img)
    alto, ancho, _ = matriz_pixeles.shape
    puntos_3d = matriz_pixeles.reshape(-1, 3).astype(np.float32)
    return img, puntos_3d, alto, ancho

def inicializar_kmeans_plusplus(puntos_3d, K):
    n_pixeles = puntos_3d.shape[0]
    centroides = np.empty((K, 3), dtype=np.float32)
    centroides[0] = puntos_3d[np.random.randint(0, n_pixeles)]
    dist_min_sq = np.full(n_pixeles, np.inf, dtype=np.float32)
    
    for k in range(1, K):
        diferencia = puntos_3d - centroides[k - 1]
        dist_nuevo = np.sum(diferencia * diferencia, axis=1)
        dist_min_sq = np.minimum(dist_min_sq, dist_nuevo)
        suma_dist = np.sum(dist_min_sq, dtype=np.float64)
        
        if suma_dist <= 0.0:
            idx = np.random.randint(0, n_pixeles)
        else:
            idx = np.random.choice(n_pixeles, p=dist_min_sq / suma_dist)
        centroides[k] = puntos_3d[idx]
    return centroides

def ejecutar_kmeans_sin_octree(puntos_3d, K, max_iter=25, tolerancia=0.5, usar_kdtree=True):
    n_pixeles = puntos_3d.shape[0]
    if usar_kdtree:
        centroides = inicializar_kmeans_plusplus(puntos_3d, K)
    else:
        centroides = puntos_3d[np.random.choice(n_pixeles, K, replace=True)].copy()
        
    for _ in range(max_iter):
        if usar_kdtree:
            arbol = cKDTree(centroides)
            _, etiquetas = arbol.query(puntos_3d, k=1, workers=-1)
        else:
            dist_sq = np.sum((puntos_3d[:, np.newaxis, :] - centroides) ** 2, axis=2)
            etiquetas = np.argmin(dist_sq, axis=1)
            
        conteos = np.bincount(etiquetas, minlength=K)
        nuevos_centroides = np.zeros_like(centroides)
        for c in range(3):
            nuevos_centroides[:, c] = np.bincount(etiquetas, weights=puntos_3d[:, c], minlength=K)
            
        vacios = conteos == 0
        nuevos_centroides /= np.where(vacios, 1, conteos)[:, np.newaxis]
        if np.any(vacios):
            nuevos_centroides[vacios] = puntos_3d[np.random.randint(0, n_pixeles, size=np.sum(vacios))]
            
        if np.max(np.linalg.norm(centroides - nuevos_centroides, axis=1)) < tolerancia:
            break
        centroides = nuevos_centroides
    return etiquetas, centroides

def comprimir_octree_vectorizado(puntos_3d, profundidad=5):
    rgb_uint8 = puntos_3d.astype(np.uint8)
    shift = 8 - profundidad
    r_bits = (rgb_uint8[:, 0] >> shift).astype(np.uint32)
    g_bits = (rgb_uint8[:, 1] >> shift).astype(np.uint32)
    b_bits = (rgb_uint8[:, 2] >> shift).astype(np.uint32)
    
    id_celda = (r_bits << (2 * profundidad)) | (g_bits << profundidad) | b_bits
    _, mapa_inverso, pesos = np.unique(id_celda, return_inverse=True, return_counts=True)
    n_celdas = len(pesos)
    
    colores_celda = np.zeros((n_celdas, 3), dtype=np.float32)
    for c in range(3):
        colores_celda[:, c] = np.bincount(mapa_inverso, weights=puntos_3d[:, c], minlength=n_celdas)
    colores_celda /= pesos[:, np.newaxis]
    return colores_celda, pesos.astype(np.float32), mapa_inverso

def ejecutar_pipeline_octree(puntos_3d, K, profundidad_octree=5, max_iter=25, tolerancia=0.5):
    colores_celda, pesos, mapa_inverso = comprimir_octree_vectorizado(puntos_3d, profundidad_octree)
    n_celdas = colores_celda.shape[0]
    
    # K-means++ ponderado
    centroides = np.empty((K, 3), dtype=np.float32)
    prob_init = pesos.astype(np.float64) / np.sum(pesos, dtype=np.float64)
    centroides[0] = colores_celda[np.random.choice(n_celdas, p=prob_init)]
    dist_min_sq = np.full(n_celdas, np.inf, dtype=np.float32)
    
    for k in range(1, K):
        dif = colores_celda - centroides[k - 1]
        dist_min_sq = np.minimum(dist_min_sq, np.sum(dif * dif, axis=1))
        costos = dist_min_sq.astype(np.float64) * pesos.astype(np.float64)
        suma = np.sum(costos)
        idx = np.random.randint(0, n_celdas) if suma <= 0 else np.random.choice(n_celdas, p=costos / suma)
        centroides[k] = colores_celda[idx]
        
    for _ in range(max_iter):
        arbol = cKDTree(centroides)
        _, etiquetas_celdas = arbol.query(colores_celda, k=1, workers=-1)
        pesos_cluster = np.bincount(etiquetas_celdas, weights=pesos, minlength=K)
        nuevos_centroides = np.zeros_like(centroides)
        
        for c in range(3):
            nuevos_centroides[:, c] = np.bincount(
                etiquetas_celdas, weights=colores_celda[:, c] * pesos, minlength=K
            )
            
        vacios = pesos_cluster == 0
        nuevos_centroides /= np.where(vacios, 1.0, pesos_cluster)[:, np.newaxis]
        if np.any(vacios):
            nuevos_centroides[vacios] = colores_celda[np.random.randint(0, n_celdas, size=np.sum(vacios))]
            
        if np.max(np.linalg.norm(centroides - nuevos_centroides, axis=1)) < tolerancia:
            break
        centroides = nuevos_centroides
        
    return etiquetas_celdas[mapa_inverso], centroides

# =====================================================================
# 2. MÉTRICAS DE VALIDACIÓN Y BENCHMARKING
# =====================================================================

def calcular_psnr(original, comprimida):
    """Calcula el Error Cuadrático Medio (MSE) y Peak Signal-to-Noise Ratio (dB)."""
    mse = np.mean((original - comprimida) ** 2)
    if mse == 0:
        return 0.0, float('inf')
    psnr = 20 * np.log10(255.0 / np.sqrt(mse))
    return mse, psnr

def correr_benchmark_escalabilidad(img_pil, K=64):
    print("\n--- INICIANDO BENCHMARK DE ESCALABILIDAD (Tiempo vs Píxeles) ---")
    resoluciones = [
        (300, 300),     # 90,000 px
        (600, 600),     # 360,000 px
        (1000, 1000),   # 1,000,000 px
        (1500, 1500),   # 2,250,000 px
        (2200, 2200),   # 4,840,000 px
    ]
    
    conteo_pixeles = []
    tiempos_bruta = []
    tiempos_kdtree = []
    tiempos_octree = []
    
    for ancho, alto in resoluciones:
        img_res = img_pil.resize((ancho, alto), Image.Resampling.BILINEAR)
        pts = np.array(img_res).reshape(-1, 3).astype(np.float32)
        n_px = pts.shape[0]
        conteo_pixeles.append(n_px / 1e6)  # En megapíxeles
        print(f"Evaluando resolución {ancho}x{alto} ({n_px:,} píxeles)...")
        
        # 1. Fuerza bruta (Solo hasta 1M píxeles para evitar desbordamiento de RAM)
        if n_px <= 1_000_000:
            t0 = time.time()
            ejecutar_kmeans_sin_octree(pts, K=K, usar_kdtree=False)
            tiempos_bruta.append(time.time() - t0)
        else:
            tiempos_bruta.append(np.nan)
            
        # 2. Optimización 2: KD-Tree
        t0 = time.time()
        ejecutar_kmeans_sin_octree(pts, K=K, usar_kdtree=True)
        tiempos_kdtree.append(time.time() - t0)
        
        # 3. Optimización 3: Octree + KD-Tree
        t0 = time.time()
        ejecutar_pipeline_octree(pts, K=K, profundidad_octree=5)
        tiempos_octree.append(time.time() - t0)
        
    return conteo_pixeles, tiempos_bruta, tiempos_kdtree, tiempos_octree

def generar_dashboard_validacion(puntos_3d, etiquetas, centroides, datos_benchmark, K, ruta_salida):
    conteo_px, t_bruta, t_kdtree, t_octree = datos_benchmark
    
    fig = plt.figure(figsize=(15, 6), dpi=120)
    fig.suptitle(f"Validación de Ingeniería: Cuantización de Color K-Means (K={K})", fontsize=14, fontweight='bold')
    
    # --- GRÁFICA 1: TIEMPO VS PÍXELES ---
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(conteo_px, t_bruta, 'o--', color='#e74c3c', linewidth=2, label='1. Línea Base (Fuerza Bruta O(N·K))')
    ax1.plot(conteo_px, t_kdtree, 's-', color='#f39c12', linewidth=2, label='2. Opt. KD-Tree O(N log K)')
    ax1.plot(conteo_px, t_octree, '^-', color='#27ae60', linewidth=2.5, label='3. Opt. Octree + KD-Tree O(N + M log K)')
    
    ax1.set_title("Escalabilidad Computacional (Tiempo vs. Megapíxeles)", fontsize=11)
    ax1.set_xlabel("Tamaño de la Imagen (Millones de Píxeles)")
    ax1.set_ylabel("Tiempo de Ejecución (Segundos)")
    ax1.grid(True, linestyle=':', alpha=0.7)
    ax1.legend()
    
    # --- GRÁFICA 2: ESPACIO DE COLOR 3D (RGB) ---
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    
    # Submuestreo de 4,000 píxeles para fluidez visual en el scatter 3D
    n_muestra = min(4000, puntos_3d.shape[0])
    idx_muestra = np.random.choice(puntos_3d.shape[0], n_muestra, replace=False)
    muestra_pts = puntos_3d[idx_muestra]
    
    ax2.scatter(
        muestra_pts[:, 0], muestra_pts[:, 1], muestra_pts[:, 2],
        c=muestra_pts / 255.0, s=4, alpha=0.35, label='Píxeles Originales (Muestra)'
    )
    
    # Graficar los K centroides finales
    centroides_clip = np.clip(centroides, 0, 255)
    ax2.scatter(
        centroides_clip[:, 0], centroides_clip[:, 1], centroides_clip[:, 2],
        c=centroides_clip / 255.0, s=90, edgecolors='black', linewidths=1.2,
        marker='o', label=f'Centroides Finales (K={K})'
    )
    
    ax2.set_title("Distribución de Centroides en el Cubo RGB", fontsize=11)
    ax2.set_xlabel("Canal Rojo (R)")
    ax2.set_ylabel("Canal Verde (G)")
    ax2.set_zlabel("Canal Azul (B)")
    ax2.set_xlim(0, 255)
    ax2.set_ylim(0, 255)
    ax2.set_zlim(0, 255)
    ax2.legend(loc='upper left')
    
    plt.tight_layout()
    plt.savefig(ruta_salida, bbox_inches='tight')
    print("\nGráfica guardada exitosamente en '{ruta_salida}'.")
    plt.show()

# =====================================================================
# 3. EJECUCIÓN PRINCIPAL
# =====================================================================

if __name__ == "__main__":
    np.random.seed(42)  # Semilla fija para reproducibilidad científica
    RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
    ruta_entrada = RAIZ_PROYECTO / "input" / "lobostudio-hamburg-75377.png"
    ruta_grafica = RAIZ_PROYECTO / "output" / "validacion_proyecto_kmeans.png"
    
    K_OBJETIVO = 64
    img_pil, puntos_3d, alto, ancho = cargar_imagen(str(ruta_entrada))
    # 1. Ejecutar el pipeline completo sobre la imagen original y medir PSNR
    t0 = time.time()
    etiquetas, centroides = ejecutar_pipeline_octree(puntos_3d, K=K_OBJETIVO, profundidad_octree=5)
    t_total = time.time() - t0
    puntos_comprimidos = centroides[etiquetas]
    mse, psnr = calcular_psnr(puntos_3d, puntos_comprimidos)

    print(f"=== RESULTADOS SOBRE IMAGEN ORIGINAL ({ancho}x{alto}) ===")
    print(f"Tiempo Pipeline Completo (K={K_OBJETIVO}): {t_total:.4f} segundos")
    print(f"Error Cuadrático Medio (MSE): {mse:.2f}")
    print(f"Calidad Visual (PSNR): {psnr:.2f} dB")
    # 2. Correr pruebas de escalabilidad
    datos_bench = correr_benchmark_escalabilidad(img_pil, K=K_OBJETIVO)
    # 3. Generar y guardar gráficas de validación
    generar_dashboard_validacion(puntos_3d, etiquetas, centroides, datos_bench, K=K_OBJETIVO, ruta_salida=str(ruta_grafica))