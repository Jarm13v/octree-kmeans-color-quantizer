import numpy as np
import time
from pathlib import Path
from PIL import Image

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

def kmeans_tradicional(puntos_3d, K, max_iter=30, tolerancia=1e-4):
    print(f"Iniciando K-means tradicional con K={K}...")
    
    indices_aleatorios = np.random.choice(puntos_3d.shape[0], K, replace=False)
    centroides = puntos_3d[indices_aleatorios].copy()
    
    for i in range(max_iter):
        distancias_cuadradas = np.sum((puntos_3d[:, np.newaxis, :] - centroides) ** 2, axis=2)
        etiquetas = np.argmin(distancias_cuadradas, axis=1)
        
        nuevos_centroides = np.zeros_like(centroides)
        for k in range(K):
            pixeles_del_grupo = puntos_3d[etiquetas == k]
            
            if len(pixeles_del_grupo) == 0:
                nuevos_centroides[k] = puntos_3d[np.random.choice(puntos_3d.shape[0])]
            else:
                nuevos_centroides[k] = pixeles_del_grupo.mean(axis=0)
        
        desplazamiento = np.sqrt(np.sum((centroides - nuevos_centroides) ** 2))
        print(f"  -> Iteración {i+1}/{max_iter} - Desplazamiento de centroides: {desplazamiento:.4f}")
        
        if desplazamiento < tolerancia:
            print("¡El algoritmo ha convergido!")
            break
            
        centroides = nuevos_centroides
        
    return etiquetas, centroides


if __name__ == "__main__":
    RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
    ruta_entrada = RAIZ_PROYECTO / "input" / "lobostudio-hamburg-75377.png"
    ruta_salida = RAIZ_PROYECTO / "output" / "resultado_kmeans_tradicional.png"

    puntos_3d, alto, ancho = cargar_imagen(str(ruta_entrada))

    tiempo_inicio = time.time()
    # Se usa K=32 en el enfoque tradicional debido al alto costo de memoria del broadcasting O(N*K)
    etiquetas, centroides_finales = kmeans_tradicional(puntos_3d, K=32)
    tiempo_fin = time.time()

    print(f"\nTiempo total de ejecución: {tiempo_fin - tiempo_inicio:.2f} segundos.")

    puntos_comprimidos = centroides_finales[etiquetas]
    guardar_imagen_comprimida(puntos_comprimidos, alto, ancho, str(ruta_salida))