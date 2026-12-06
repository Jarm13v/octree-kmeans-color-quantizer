import numpy as np
import time
from PIL import Image
from scipy.spatial import cKDTree
from pathlib import Path

def cargar_imagen(ruta):
    img = Image.open(ruta).convert('RGB')
    matriz_pixeles = np.array(img)
    alto, ancho, canales = matriz_pixeles.shape
    puntos_3d = matriz_pixeles.reshape(-1, 3).astype(np.float32)
    return puntos_3d, alto, ancho

def guardar_resultado(etiquetas, centroides, alto, ancho, ruta_salida, calidad=80):
    """
    Guarda la imagen cuantizada adaptando el formato según la extensión de salida:
    - '.png': Guarda en Modo Paleta Indexada (8-bit, sin pérdida extra sobre los índices).
    - '.webp' / '.jpg': Reconstruye RGB y aplica compresión espacial moderna de bajo peso.
    """
    extension = ruta_salida.lower().split('.')[-1]
    
    if extension == 'png':
        # 1. Guardado Indexado de 8 bits (1 byte por píxel + tabla de paleta)
        matriz_indices = etiquetas.reshape(alto, ancho).astype(np.uint8)
        img_indexada = Image.fromarray(matriz_indices, mode='P')
        
        paleta_rgb = np.clip(centroides, 0, 255).astype(np.uint8)
        if paleta_rgb.shape[0] < 256:
            relleno = np.zeros((256 - paleta_rgb.shape[0], 3), dtype=np.uint8)
            paleta_rgb = np.vstack([paleta_rgb, relleno])
            
        img_indexada.putpalette(paleta_rgb.flatten().tolist())
        img_indexada.save(ruta_salida, optimize=True)
        
    elif extension in ('webp', 'jpg', 'jpeg'):
        # 2. Guardado de Alta Eficiencia Espacial (ideal para fotografías pesadas)
        colores_rgb = np.clip(centroides[etiquetas], 0, 255).astype(np.uint8)
        matriz_rgb = colores_rgb.reshape(alto, ancho, 3)
        img_rgb = Image.fromarray(matriz_rgb)
        
        if extension == 'webp':
            img_rgb.save(ruta_salida, quality=calidad, method=6)
        else:
            img_rgb.save(ruta_salida, quality=calidad, optimize=True)
    else:
        raise ValueError(f"Formato no soportado: .{extension}. Usa .png, .webp o .jpg")

def comprimir_octree_vectorizado(puntos_3d, profundidad=5):
    """
    Subdivide el espacio RGB hasta la profundidad dada (1 a 8) mediante desplazamientos de bits.
    Agrupa millones de píxeles en M celdas representativas con sus pesos exactos.
    """
    # Convertir a uint8 para operaciones de bits ultrarrápidas
    rgb_uint8 = puntos_3d.astype(np.uint8)
    shift = 8 - profundidad
    
    # Extraer los 'profundidad' bits más significativos de cada canal (R, G, B)
    r_bits = (rgb_uint8[:, 0] >> shift).astype(np.uint32)
    g_bits = (rgb_uint8[:, 1] >> shift).astype(np.uint32)
    b_bits = (rgb_uint8[:, 2] >> shift).astype(np.uint32)
    
    # Empaquetar en un identificador único de celda del Octree (3 * profundidad bits)
    id_celda = (r_bits << (2 * profundidad)) | (g_bits << profundidad) | b_bits
    
    # Obtener celdas activas y mapear cada píxel a su celda correspondiente
    _, mapa_inverso, pesos = np.unique(id_celda, return_inverse=True, return_counts=True)
    n_celdas = len(pesos)
    
    # Calcular el color promedio real dentro de cada celda del Octree
    colores_celda = np.zeros((n_celdas, 3), dtype=np.float32)
    for canal in range(3):
        colores_celda[:, canal] = np.bincount(
            mapa_inverso, weights=puntos_3d[:, canal], minlength=n_celdas
        )
    colores_celda /= pesos[:, np.newaxis]
    
    return colores_celda, pesos.astype(np.float32), mapa_inverso

def inicializar_kmeans_plusplus_ponderado(puntos, pesos, K):
    """
    K-means++ ponderado por la frecuencia de cada celda del Octree.
    """
    n_puntos = puntos.shape[0]
    centroides = np.empty((K, 3), dtype=np.float32)
    
    # Primer centroide ponderado por la cantidad de píxeles que representa
    prob_inicial = pesos.astype(np.float64) / np.sum(pesos, dtype=np.float64)
    idx_inicial = np.random.choice(n_puntos, p=prob_inicial)
    centroides[0] = puntos[idx_inicial]
    
    dist_min_sq = np.full(n_puntos, np.inf, dtype=np.float32)
    
    for k in range(1, K):
        diferencia = puntos - centroides[k - 1]
        dist_nuevo_centroide = np.sum(diferencia * diferencia, axis=1)
        dist_min_sq = np.minimum(dist_min_sq, dist_nuevo_centroide)
        
        # Ponderar la distancia cuadrada por el peso de la celda
        costos_ponderados = dist_min_sq.astype(np.float64) * pesos.astype(np.float64)
        suma_costos = np.sum(costos_ponderados)
        
        if suma_costos <= 0.0:
            idx_siguiente = np.random.randint(0, n_puntos)
        else:
            probabilidades = costos_ponderados / suma_costos
            idx_siguiente = np.random.choice(n_puntos, p=probabilidades)
            
        centroides[k] = puntos[idx_siguiente]
        
    return centroides

def kmeans_octree_kdtree(puntos_3d, K, profundidad_octree=6, max_iter=30, tolerancia=0.5):
    print(f"Iniciando Pipeline Completo (Octree prof={profundidad_octree} + K-means++ + KD-Tree) con K={K}...")
    
    # FASE 0: PRE-PROCESAMIENTO CON OCTREE
    t_oct_0 = time.time()
    colores_celda, pesos, mapa_inverso = comprimir_octree_vectorizado(puntos_3d, profundidad=profundidad_octree)
    n_celdas = colores_celda.shape[0]
    print(f"  -> Octree redujo {puntos_3d.shape[0]:,} píxeles a {n_celdas:,} celdas en {time.time() - t_oct_0:.4f}s")
    
    # FASE 1: INICIALIZACIÓN K-MEANS++ PONDERADO (sobre M celdas, no N píxeles)
    t_init_0 = time.time()
    centroides = inicializar_kmeans_plusplus_ponderado(colores_celda, pesos, K)
    print(f"  -> Inicialización K-means++ completada en {time.time() - t_init_0:.4f}s")
    
    # FASE 2: ITERACIONES DE K-MEANS CON KD-TREE Y CENTROS DE MASA PONDERADOS
    for i in range(max_iter):
        arbol_centroides = cKDTree(centroides)
        _, etiquetas_celdas = arbol_centroides.query(colores_celda, k=1, workers=-1)
        
        # Suma de pesos por cada clúster k
        pesos_por_cluster = np.bincount(etiquetas_celdas, weights=pesos, minlength=K)
        nuevos_centroides = np.zeros_like(centroides)
        
        for canal in range(3):
            nuevos_centroides[:, canal] = np.bincount(
                etiquetas_celdas,
                weights=colores_celda[:, canal] * pesos,
                minlength=K
            )
            
        vacios = pesos_por_cluster == 0
        pesos_seguros = np.where(vacios, 1.0, pesos_por_cluster)
        nuevos_centroides /= pesos_seguros[:, np.newaxis]
        
        if np.any(vacios):
            n_vacios = np.sum(vacios)
            nuevos_centroides[vacios] = colores_celda[np.random.randint(0, n_celdas, size=n_vacios)]
            
        movimiento_por_centroide = np.linalg.norm(centroides - nuevos_centroides, axis=1)
        desplazamiento = np.max(movimiento_por_centroide)
        
        print(f"  -> Iteración {i+1}/{max_iter} - Desplazamiento máx: {desplazamiento:.4f}")
        
        if desplazamiento < tolerancia:
            print(f"¡El algoritmo ha convergido en {i+1} iteraciones!")
            break
            
        centroides = nuevos_centroides
        
    # FASE 3: RECONSTRUCCIÓN VECTORIZADA DE LA IMAGEN COMPLETA O(N)
    etiquetas_finales_pixeles = etiquetas_celdas[mapa_inverso]
    return etiquetas_finales_pixeles, centroides


if __name__ == "__main__":
    RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
    ruta_entrada = RAIZ_PROYECTO / "input" / "lobostudio-hamburg-75377.png"
    ruta_salida = RAIZ_PROYECTO / "output" / "resultado_pipeline_completo.png"

    puntos_3d, alto, ancho = cargar_imagen(str(ruta_entrada))

    tiempo_inicio = time.time()
    etiquetas, centroides_finales = kmeans_octree_kdtree(
        puntos_3d, 
        K=256, 
        profundidad_octree=6,
        tolerancia=0.5
    )
    tiempo_fin = time.time()

    print(f"\nTiempo total de ejecución (Octree + K-means++ + KD-Tree): {tiempo_fin - tiempo_inicio:.4f} segundos.")

    guardar_resultado(etiquetas, centroides_finales, alto, ancho, str(ruta_salida))