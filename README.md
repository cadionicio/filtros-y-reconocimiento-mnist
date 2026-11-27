# Representación de imágenes con filtros y reconocimiento de dígitos (MNIST)

Proyecto del curso de Inteligencia Artificial (SI077, 2026-II). Tiene dos partes:

1. **Filtros de imágenes:** aplicar un banco de 48 filtros a fotos de animales para ver qué filtros ayudan a diferenciarlos.
2. **Reconocimiento de dígitos:** entrenar y comparar tres modelos de machine learning que reconocen números escritos a mano.

Todo el trabajo está en el notebook `filtros_y_reconocimiento_mnist.ipynb`.

---

## Parte 1: Representación de imágenes con filtros

### Qué se hizo
- Se usaron 6 imágenes: 2 de cardenales, 2 de leopardos y 2 de pandas.
- Cada imagen se convirtió a escala de grises y se redimensionó a 100×100 píxeles.
- Se generó el banco de filtros **Leung-Malik**, que tiene 48 filtros de 49×49: filtros de bordes y de barras en distintas orientaciones y tamaños, filtros gaussianos y filtros Laplacianos de Gaussiana.
- Cada imagen se convolucionó con cada uno de los 48 filtros.
- Para cada filtro se guardó una figura con el filtro y las respuestas de las 6 imágenes (carpeta `responses/`, que se crea al ejecutar el notebook).

### Resultados
Se eligieron dos filtros (carpeta `submit/`):

| Archivo | Filtro | Observación |
|---|---|---|
| `filter_1.png` | 19 (línea horizontal pequeña) | Las imágenes del mismo animal dan respuestas parecidas y las de animales distintos se diferencian. Los leopardos muestran muchas líneas por las manchas del pelaje, los cardenales casi ninguna y los pandas una cantidad intermedia. |
| `filter_2.png` | 47 (círculo grande) | Todas las respuestas se ven borrosas y parecidas, por lo que no permite diferenciar a los animales. |

**Conclusión:** los filtros pequeños detectan detalles de la imagen y sirven para reconocer al animal. Los filtros muy grandes eliminan esos detalles.

---

## Parte 2: Reconocimiento de dígitos con MNIST

Se usó el dataset [MNIST](https://www.openml.org/d/554), que tiene 70 000 imágenes de números escritos a mano (del 0 al 9), de 28×28 píxeles cada una. Se trabajó con una muestra estratificada del 10% (7 000 imágenes) y los píxeles se dividieron entre 255 para que queden entre 0 y 1.

### 1. Comparación de modelos con su configuración por defecto
Validación cruzada de 3 partes:

| Modelo | Accuracy | Desviación estándar |
|---|---|---|
| k-Nearest Neighbors | 0.9309 | 0.0042 |
| Regresión Logística | 0.8923 | 0.0074 |
| SVM Lineal | 0.8636 | 0.0088 |

### 2. Ajuste de hiperparámetros con GridSearchCV
Se probaron distintos valores de `k` (kNN) y de `C` (Regresión Logística y SVM Lineal), y se graficó el score de entrenamiento y de prueba para identificar underfitting y overfitting.

| Modelo | Mejor valor | Accuracy |
|---|---|---|
| k-Nearest Neighbors | k = 5 | 0.9309 |
| Regresión Logística | C = 0.1 | 0.9026 |
| SVM Lineal | C = 0.01 | 0.8967 |

- En kNN, `k = 1` produce overfitting y valores grandes de `k` (50 o más) producen underfitting.
- En la Regresión Logística y la SVM, valores de `C` muy pequeños producen underfitting y valores grandes producen overfitting.

### 3. Análisis de errores
Se dividió la muestra en entrenamiento (75%) y prueba (25%), y se entrenó la Regresión Logística con `C = 0.1`, que obtuvo 89.8% de aciertos. Se revisaron ejemplos mal clasificados y la matriz de confusión. Las confusiones más frecuentes fueron:

- 3 confundido con 5
- 4 y 9, en ambos sentidos
- 8 confundido con 5, 1 y 3
- 7 confundido con 9

El 8 fue el número con más errores y el 0 y el 1 los que tuvieron menos.

### 4. Visualización de los coeficientes
Se dibujaron los coeficientes de la Regresión Logística y de la SVM Lineal como imágenes de 28×28, una por cada número. Se observa que:

- Los dos modelos dan importancia a los píxeles del centro de la imagen, donde se escriben los números. Los bordes no influyen.
- En algunos números se reconoce la forma, por ejemplo el anillo del 0 o la línea vertical del 1.
- Los dos modelos aprenden patrones muy parecidos. La diferencia es que los coeficientes de la SVM son más pequeños por usar un valor de `C` menor.

---

## Estructura del proyecto

```
├── filtros_y_reconocimiento_mnist.ipynb   # Notebook con el código, resultados y explicaciones
├── imagenes/                   # Imágenes de entrada
├── submit/                     # Filtros elegidos (filter_1.png y filter_2.png)
└── README.md
```

Al ejecutar el notebook se crea la carpeta `responses/` con las respuestas de las imágenes a los 48 filtros. No se incluye en el repositorio porque se puede generar de nuevo.

---

## Cómo ejecutarlo

1. Clonar el repositorio y entrar a la carpeta.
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
   pip install numpy scipy opencv-python matplotlib pandas scikit-learn openml preamble ipykernel
   ```
4. Abrir el notebook en Jupyter o VS Code, seleccionar el entorno `.venv` como kernel y ejecutar todas las celdas en orden.

La primera ejecución descarga MNIST desde OpenML, por lo que necesita conexión a internet y puede tardar unos minutos.

---

## Tecnologías

- Python
- NumPy, SciPy y OpenCV para el procesamiento de imágenes
- Matplotlib para los gráficos
- pandas y OpenML para cargar los datos
- scikit-learn para los modelos de machine learning

---

## Autores

- Dionicio Achachagua, Cesar Alonso
- Huasco Surichaqui, Gerardo Manuel
