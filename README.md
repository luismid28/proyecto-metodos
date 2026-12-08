# Calculadora de Métodos Numéricos impulsada por IA

Aplicación web interactiva que combina un modelo de lenguaje (**Gemini**) como clasificador y extractor de parámetros con un **motor de cálculo numérico en Python** para resolver problemas matemáticos paso a paso, verificar su precisión y mostrar la traza de ejecución.

## Características principales

* **Clasificación inteligente y abstención:** El modelo clasifica problemas en lenguaje natural (*raíces, sistemas lineales, interpolación, integración/derivación, ecuaciones diferenciales ordinarias y errores*) consultando un catálogo estructurado. Si el problema está fuera de alcance (ej. optimización) o faltan datos, lo indica sin inventar soluciones.
* **Cálculo 100% determinista en Python:** La IA nunca realiza operaciones aritméticas en texto; invoca funciones puras locales mediante *Function Calling* (`google-genai`).
* **Evaluación segura de expresiones:** Analizador sintáctico basado en `ast` que valida fórmulas en texto, bloquea código no permitido y controla errores de dominio, desbordamiento o división entre cero.
* **Verificación automática:** Antes de responder, el sistema refina el paso (`h/2` o `2*n`), compara contra soluciones exactas si se proveen y evalúa la estabilidad local (`h < 2/|λ|`) en problemas de valor inicial (PVI).
* **Transparencia total:** Muestra el método seleccionado, los argumentos extraídos, una tabla de iteraciones/pasos, estimación de error, el proceso de pensamiento (`ThinkingConfig`) y la traza de llamadas/respuestas.

---

## Arquitectura del proyecto

```text
app_metodos/
├── app.py                  # Interfaz Gradio, orquestación con Gemini, verificación y formato de salida
├── metodos_numericos.py    # Catálogo y 19 algoritmos numéricos puros con retorno JSON estandarizado
├── test_uno.py             # Pruebas unitarias directas del motor numérico
└── README.md               # Documentación del proyecto

```

### Flujo de ejecución

1. **Entrada:** El usuario ingresa un enunciado en lenguaje natural desde la interfaz de **Gradio**.
2. **Razonamiento y selección:** `gemini-3.5-flash-lite` analiza el texto contra `CATALOGO_METODOS`, extrae los parámetros y dispara la llamada a la herramienta correspondiente.
3. **Ejecución y contrato JSON:** La función en `metodos_numericos.py` ejecuta el algoritmo y devuelve un JSON uniforme con 5 claves: `metodo`, `exito`, `resultado`, `procedimiento` y `error`.
4. **Verificación y reporte:** `app.py` ejecuta comprobaciones de refinamiento/estabilidad y renderiza el resultado, la tabla de pasos y la traza.

---

## Métodos disponibles

| Categoría | Métodos incluidos |
| --- | --- |
| **Errores y punto flotante** | Error absoluto y relativo, redondeo y truncamiento, propagación de errores, representación IEEE 754 (32/64 bits) |
| **Raíces de ecuaciones** | Bisección, Newton-Raphson |
| **Sistemas lineales** | Eliminación Gaussiana con pivoteo, Factorización LU, Jacobi, Gauss-Seidel |
| **Interpolación y ajuste** | Interpolación de Lagrange, Diferencias divididas de Newton, Mínimos cuadrados |
| **Integración y derivación** | Trapecio (simple y compuesto), Simpson 1/3, Diferencias finitas |
| **Ecuaciones diferenciales (PVI)** | Euler ($O(h)$), Runge-Kutta 4 ($O(h^4)$), Adams-Bashforth de 2 pasos |

---

## Requisitos e instalación

* **Python 3.10+**
* Una clave de API gratuita de **Google AI Studio** (`GEMINI_API_KEY`)

1. **Clonar o descargar el proyecto** y ubicarse en la carpeta:
```bash
cd app_metodos

```


2. **Instalar dependencias:**
```bash
pip install gradio google-genai numpy

```


3. **Configurar la API Key (opcional, también puede ingresarse en la interfaz):**
```bash
# En Windows (PowerShell)
$env:GEMINI_API_KEY="tu_api_key_aqui"

# En Linux / macOS
export GEMINI_API_KEY="tu_api_key_aqui"

```



---

## Uso

Ejecuta la aplicación local:

```bash
python app.py

```

Abre en tu navegador la URL local que muestra Gradio (generalmente `[http://127.0.0.1:7860](http://127.0.0.1:7860)`) y prueba con enunciados como:

* **PVI:** *"Resuelve `dy/dx = -2*x*y` con `y(0) = 1`, paso `h = 0.1` y `n = 4` pasos usando RK4."*
* **Raíces:** *"Encuentra una raíz de `x^3 - x - 2 = 0` en `[1, 2]` con tolerancia `1e-5` por bisección."*
* **Sistemas lineales:** *"Resuelve por Gauss-Seidel `A = [[4, -1, 0], [-1, 4, -1], [0, -1, 4]]`, `b = [15, 10, 10]` desde `[0, 0, 0]`."*
* **Integración:** *"Calcula la integral de `sin(x)` en `[0, 3.14159265]` con `n = 4` subintervalos usando Simpson."*

---

## Limitaciones y seguridad

* **Evaluación restringida:** Las expresiones matemáticas tienen un límite de 500 caracteres y solo admiten operadores aritméticos básicos y funciones matemáticas estándar (`sin`, `cos`, `exp`, `log`, `sqrt`, etc.).
* **Topes computacionales:** Máximo 1,000 iteraciones en métodos iterativos, 10,000 pasos/subintervalos, matrices de hasta $50 \times 50$ y entre 1 y 200 puntos en ajuste/interpolación.