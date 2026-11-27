# Filtros de imágenes y reconocimiento de dígitos con MNIST

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.1-5C3EE8?logo=opencv&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

Proyecto del curso de Inteligencia Artificial (SI077, 2026-II).

El proyecto tiene dos partes:

1. **Representación de imágenes con filtros:** se aplica un banco de 48 filtros a fotos de animales para identificar qué filtros permiten diferenciarlos.
2. **Reconocimiento de dígitos:** se entrenan y comparan tres modelos de machine learning que reconocen números escritos a mano.

Todo el código, los resultados y las explicaciones están en el notebook [`filtros_y_reconocimiento_mnist.ipynb`](filtros_y_reconocimiento_mnist.ipynb).

## Contenido

- [Parte 1: Representación de imágenes con filtros](#parte-1-representación-de-imágenes-con-filtros)
- [Parte 2: Reconocimiento de dígitos con MNIST](#parte-2-reconocimiento-de-dígitos-con-mnist)
- [Resumen de resultados](#resumen-de-resultados)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Instalación y uso](#instalación-y-uso)
- [Tecnologías](#tecnologías)
- [Autores](#autores)

---

## Parte 1: Representación de imágenes con filtros

### Objetivo
Medir cómo responden distintas imágenes a un banco de filtros y encontrar qué filtros sirven para diferenciar animales.

### Procedimiento
1. Se usaron 6 imágenes: 2 de cardenales, 2 de leopardos y 2 de pandas.
2. Cada imagen se convirtió a escala de grises y se redimensionó a 100×100 píxeles.
3. Se generó el banco de filtros [Leung-Malik](https://www.robots.ox.ac.uk/~vgg/research/texclass/filters.html), formado por 48 filtros de 49×49:
   - 18 filtros de bordes y 18 de barras (3 tamaños y 6 orientaciones)
   - 4 filtros gaussianos
   - 8 filtros Laplacianos de Gaussiana
4. Cada imagen se convolucionó con los 48 filtros (288 convoluciones en total).
5. Para cada filtro se generó una figura con el filtro y las respuestas de las 6 imágenes.

### Resultados

| Filtro 19: sí diferencia a los animales | Filtro 47: no diferencia a los animales |
|:---:|:---:|
| <img src="submit/filter_1.png" width="300"> | <img src="submit/filter_2.png" width="300"> |

- **Filtro 19 (línea horizontal pequeña):** las imágenes del mismo animal dan respuestas parecidas y las de animales distintos se diferencian. Los leopardos muestran muchas líneas por las manchas del pelaje, los cardenales casi ninguna porque el fondo es liso, y los pandas una cantidad intermedia.
- **Filtro 47 (círculo grande):** todas las respuestas se ven borrosas y parecidas, porque el filtro es tan grande que elimina los detalles.

**Conclusión:** los filtros pequeños detectan los detalles de la imagen y ayudan a reconocer al animal. Los filtros muy grandes eliminan esos detalles y hacen que todas las imágenes se vean parecidas.

---

## Parte 2: Reconocimiento de dígitos con MNIST

### Datos
Se usó el dataset [MNIST](https://www.openml.org/d/554), que contiene 70 000 imágenes de números escritos a mano (del 0 al 9), de 28×28 píxeles cada una.

- Se tomó una **muestra estratificada del 10%** (7 000 imágenes), que mantiene la misma proporción de cada número.
- Los valores de los píxeles se dividieron entre 255 para que queden entre 0 y 1.

### Modelos evaluados
- **k-Nearest Neighbors (kNN):** clasifica cada imagen según los ejemplos más parecidos.
- **Regresión Logística:** aprende un peso por cada píxel para cada número.
- **SVM Lineal:** también aprende un peso por píxel, buscando la mayor separación posible entre clases.

### 1. Comparación con la configuración por defecto
Evaluación con validación cruzada de 3 partes:

| Modelo | Accuracy | Desviación estándar |
|---|:---:|:---:|
| k-Nearest Neighbors | **0.9309** | 0.0042 |
| Regresión Logística | 0.8923 | 0.0074 |
| SVM Lineal | 0.8636 | 0.0088 |

kNN obtuvo el mejor resultado y también el más estable entre las 3 pruebas.

### 2. Ajuste de hiperparámetros
Con `GridSearchCV` se probaron distintos valores de `k` (kNN) y de `C` (Regresión Logística y SVM Lineal). Se comparó el score de entrenamiento con el de prueba para identificar underfitting y overfitting.

![Ajuste de hiperparámetros](docs/gridsearch.png)

| Modelo | Mejor valor | Accuracy por defecto | Accuracy ajustado |
|---|:---:|:---:|:---:|
| k-Nearest Neighbors | k = 5 | 0.9309 | 0.9309 |
| Regresión Logística | C = 0.1 | 0.8923 | 0.9026 |
| SVM Lineal | C = 0.01 | 0.8636 | 0.8967 |

- **kNN:** con `k = 1` hay overfitting (acierta el 100% en entrenamiento). Con valores de `k` de 50 o más hay underfitting.
- **Regresión Logística y SVM Lineal:** con `C` muy pequeño hay underfitting. Con `C` grande hay overfitting: el score de entrenamiento llega casi a 1.0 mientras que el de prueba baja.

### 3. Análisis de errores
Se dividió la muestra en entrenamiento (75%) y prueba (25%), y se entrenó la Regresión Logística con `C = 0.1`, que obtuvo **89.8%** de aciertos.

![Ejemplos mal clasificados](docs/errores.png)

Algunos errores corresponden a números mal escritos, pero otros son números claros que el modelo no reconoce, porque solo considera qué píxeles tienen tinta y no la forma del número.

<img src="docs/matriz_confusion.png" width="450">

Confusiones más frecuentes:

| Número real | Predicción | Casos |
|:---:|:---:|:---:|
| 3 | 5 | 12 |
| 9 | 4 | 9 |
| 8 | 5 | 9 |
| 4 | 9 | 8 |
| 8 | 1 | 7 |
| 7 | 9 | 7 |

El 8 fue el número con más errores (82.5% de aciertos); el 0 (97.1%) y el 1 (95.4%) fueron los que tuvieron menos.

### 4. Visualización de los coeficientes
Los 784 coeficientes de cada número se dibujaron como imágenes de 28×28. El rojo indica que la tinta en ese píxel favorece al número y el azul indica que lo descarta.

![Coeficientes de los modelos](docs/coeficientes.png)

- Los dos modelos dan importancia a los píxeles del centro. Los bordes no influyen porque casi nunca tienen tinta.
- En algunos números se reconoce la forma, como el anillo del 0 o la línea vertical del 1.
- Los dos modelos aprenden patrones muy parecidos. Los coeficientes de la SVM son más pequeños porque se usó un valor de `C` menor.

---

## Resumen de resultados

| Tarea | Resultado |
|---|---|
| Mejor filtro para diferenciar animales | Filtro 19 (línea horizontal pequeña) |
| Mejor modelo para MNIST | k-Nearest Neighbors con k = 5 (93.1%) |
| Mejora por ajuste de hiperparámetros | SVM Lineal: de 86.4% a 89.7% |
| Confusión más frecuente | 3 clasificado como 5 |

---

## Estructura del proyecto

```
filtros-y-reconocimiento-mnist/
├── filtros_y_reconocimiento_mnist.ipynb   # Notebook con el código, resultados y explicaciones
├── requirements.txt                       # Librerías necesarias
├── imagenes/                              # Imágenes de entrada de la Parte 1
├── submit/                                # Filtros elegidos (filter_1.png y filter_2.png)
├── docs/                                  # Gráficos usados en este README
└── README.md
```

Al ejecutar el notebook se crea la carpeta `responses/` con las respuestas de las imágenes a los 48 filtros. No se incluye en el repositorio porque se puede generar de nuevo.

---

## Instalación y uso

**Requisitos:** Python 3.14 o superior y conexión a internet para descargar MNIST.

1. Clonar el repositorio:
   ```bash
   git clone https://github.com/cadionicio/filtros-y-reconocimiento-mnist.git
   cd filtros-y-reconocimiento-mnist
   ```

2. Crear y activar un entorno virtual:
   ```bash
   python -m venv .venv

   # Windows
   .venv\Scripts\activate

   # Linux / macOS
   source .venv/bin/activate
   ```

3. Instalar las librerías:
   ```bash
   pip install -r requirements.txt
   ```

4. Abrir `filtros_y_reconocimiento_mnist.ipynb` en Jupyter o VS Code, seleccionar el entorno `.venv` como kernel y ejecutar todas las celdas en orden.

La primera ejecución descarga MNIST desde OpenML y puede tardar unos minutos.

---

## Tecnologías

| Librería | Uso |
|---|---|
| NumPy y SciPy | Operaciones con matrices y convolución de imágenes |
| OpenCV | Lectura, conversión a escala de grises y redimensionamiento de imágenes |
| Matplotlib | Gráficos y visualización de resultados |
| pandas y OpenML | Descarga y manejo del dataset MNIST |
| scikit-learn | Modelos, validación cruzada, búsqueda de hiperparámetros y matriz de confusión |

---

## Autores

- **Dionicio Achachagua, Cesar Alonso**
- **Huasco Surichaqui, Gerardo Manuel**
