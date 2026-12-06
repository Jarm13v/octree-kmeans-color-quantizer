import numpy as np
import time
from PIL import Image
from pathlib import Path
from scipy.spatial import cKDTree

def cargar_imagen(ruta):
    img = Image.open(ruta).convert('RGB')

    matriz_pixeles = np.array(img)
    alto, ancho, canales = matriz_pixeles.shape

    puntos_3d = matriz_pixeles.reshape(-1, 3).astype(np.float32)

    return puntos_3d, alto, ancho


def guardar_imagen_comprimida(puntos_comprimidos, alto, ancho, ruta_salida):
    puntos_comprimidos = np.clip(puntos_comprimidos, 0, 255).astype(np.uint8)

    matriz_comprimida = puntos_comprimidos.reshape(alto, ancho, 3)

    img_comprimida = Image.fromarray(matriz_comprimida)
    img_comprimida.save(ruta_salida)

def inicializar_kmeans_plusplus(puntos_3d, K):
    """
    Selecciona K centroides iniciales maximizando la dispersión en el espacio RGB.
    Complejidad de memoria: O(N) gracias a la actualización incremental.
    """
    n_pixeles = puntos_3d.shape[0]
    centroides = np.empty((K, 3), dtype=np.float32)
    
    # 1. Primer centroide elegido uniformemente al azar
    idx_inicial = np.random.randint(0, n_pixeles)
    centroides[0] = puntos_3d[idx_inicial]
    
    # Vector 1D que guarda la distancia cuadrada mínima de cada píxel a los centroides elegidos
    dist_min_sq = np.full(n_pixeles, np.inf, dtype=np.float32)
    
    for k in range(1, K):
        # 2. Calcular distancia cuadrada SOLO contra el centroide recién añadido (k - 1)
        diferencia = puntos_3d - centroides[k - 1]
        dist_nuevo_centroide = np.sum(diferencia * diferencia, axis=1)
        
        # Actualizar la distancia mínima conocida para cada píxel
        dist_min_sq = np.minimum(dist_min_sq, dist_nuevo_centroide)
        
        # 3. Calcular distribución de probabilidad (usamos float64 para evitar overflow en la suma)
        suma_distancias = np.sum(dist_min_sq, dtype=np.float64)
        
        # Robustez: Si la imagen tiene menos de K colores únicos, suma_distancias será 0
        if suma_distancias <= 0.0:
            idx_siguiente = np.random.randint(0, n_pixeles)
        else:
            probabilidades = dist_min_sq / suma_distancias
            idx_siguiente = np.random.choice(n_pixeles, p=probabilidades)
            
        centroides[k] = puntos_3d[idx_siguiente]
        
    return centroides

def kmeans_kdtree(puntos_3d, K, max_iter=30, tolerancia=0.5, metodo_init="kmeans++", usar_kdtree=True):
    print(f"Iniciando K-means (init='{metodo_init}', kdtree={usar_kdtree}) con K={K}...")
    n_pixeles = puntos_3d.shape[0]
    
    if metodo_init == "kmeans++":
        t_init_0 = time.time()
        centroides = inicializar_kmeans_plusplus(puntos_3d, K)
        print(f"  -> Inicialización K-means++ completada en {time.time() - t_init_0:.4f}s")
    else:
        indices_aleatorios = np.random.choice(n_pixeles, K, replace=True)
        centroides = puntos_3d[indices_aleatorios].copy()
    
    for i in range(max_iter):
        # FASE DE ASIGNACIÓN: O(N log K) con KD-Tree vs O(N * K) Fuerza Bruta
        if usar_kdtree:
            arbol_centroides = cKDTree(centroides)
            _, etiquetas = arbol_centroides.query(puntos_3d, k=1, workers=-1)
        else:
            distancias_cuadradas = np.sum((puntos_3d[:, np.newaxis, :] - centroides) ** 2, axis=2)
            etiquetas = np.argmin(distancias_cuadradas, axis=1)
        
        # FASE DE ACTUALIZACIÓN DE CENTROIDES
        conteos = np.bincount(etiquetas, minlength=K)
        nuevos_centroides = np.zeros_like(centroides)
        for canal in range(3):
            nuevos_centroides[:, canal] = np.bincount(
                etiquetas, weights=puntos_3d[:, canal], minlength=K
            )

        # Evitar división por cero en centroides vacíos
        vacios = conteos == 0
        conteos_seguros = np.where(vacios, 1, conteos)
        nuevos_centroides /= conteos_seguros[:, np.newaxis]

        if np.any(vacios):
            n_vacios = np.sum(vacios)
            nuevos_centroides[vacios] = puntos_3d[np.random.randint(0, n_pixeles, size=n_vacios)]
        
        movimiento_por_centroide = np.linalg.norm(centroides - nuevos_centroides, axis=1)
        desplazamiento = np.max(movimiento_por_centroide)
        
        print(f"  -> Iteración {i+1}/{max_iter} - Desplazamiento máx: {desplazamiento:.4f}")
        
        if desplazamiento < tolerancia:
            print(f"¡El algoritmo ha convergido en {i+1} iteraciones!")
            break
            
        centroides = nuevos_centroides
        
    return etiquetas, centroides


if __name__ == "__main__":
    RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
    ruta_entrada = RAIZ_PROYECTO / "input" / "lobostudio-hamburg-75377.png"
    ruta_salida = RAIZ_PROYECTO / "output" / "resultado_kmeans_kdtree.png"

    puntos_3d, alto, ancho = cargar_imagen(str(ruta_entrada))

    tiempo_inicio = time.time()
    etiquetas, centroides_finales = kmeans_kdtree(puntos_3d, K=256, metodo_init="kmeans++")
    tiempo_fin = time.time()

    print(f"\nTiempo total de ejecución: {tiempo_fin - tiempo_inicio:.2f} segundos.")

    puntos_comprimidos = centroides_finales[etiquetas]
    guardar_imagen_comprimida(puntos_comprimidos, alto, ancho, str(ruta_salida))