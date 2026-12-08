"""Métodos numéricos para un backend con Gradio y google-genai.

Todas las funciones públicas devuelven un str JSON (generado por ``_ejecutar``)
con exactamente las claves: "metodo", "exito", "resultado", "procedimiento"
y "error".

* ``procedimiento`` es una lista de líneas de texto. Las tablas tienen
  encabezado, separador y una fila por paso, con columnas alineadas, y se
  cierran con estimaciones de error o métricas cuando el método las permite.
* ``CATALOGO_METODOS`` documenta cada método (categoría, parámetros, cuándo
  aplica, condiciones, modos de fallo, orden y estabilidad).
* ``HERRAMIENTAS`` (al final) puede pasarse como ``tools`` a google-genai.

Importar este módulo no ejecuta cálculos ni pruebas.
"""

import ast
import inspect
import json
import math
import struct
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal, localcontext
from typing import Callable

import numpy as np

_MAX_ITER = 1000          # límite de iteraciones de métodos iterativos
_MAX_PASOS = 10000        # límite de subintervalos o pasos
_MAX_N = 50               # tamaño máximo de sistemas
_EPS = 1e-12

_FUNCIONES = {
    "sin": np.sin, "sen": np.sin, "cos": np.cos, "tan": np.tan,
    "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "arcsin": np.arcsin, "arccos": np.arccos, "arctan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "exp": np.exp, "log": np.log, "ln": np.log, "log10": np.log10,
    "log2": np.log2, "sqrt": np.sqrt, "abs": np.abs, "cbrt": np.cbrt,
}
_CONSTANTES = {"pi": math.pi, "e": math.e}
_OPERADORES = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod,
               ast.UAdd, ast.USub)


# ---------------------------------------------------------------- utilidades
class _Validador(ast.NodeTransformer):
    """Admite solo aritmética, variables autorizadas y funciones conocidas."""

    def __init__(self, variables: tuple):
        self.variables = variables

    def visit(self, node):
        if isinstance(node, ast.Expression):
            node.body = self.visit(node.body)
            return node
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            # float evita potencias enteras gigantes que bloqueen el servidor
            return ast.copy_location(ast.Constant(float(node.value)), node)
        if isinstance(node, ast.BinOp) and isinstance(node.op, _OPERADORES):
            node.left, node.right = self.visit(node.left), self.visit(node.right)
            return node
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, _OPERADORES):
            node.operand = self.visit(node.operand)
            return node
        if isinstance(node, ast.Attribute):          # math.sin, np.pi, ...
            if isinstance(node.value, ast.Name) and node.value.id in ("math", "np", "numpy"):
                if node.attr in _FUNCIONES or node.attr in _CONSTANTES:
                    return ast.copy_location(ast.Name(node.attr, ast.Load()), node)
        if isinstance(node, ast.Name):
            if node.id in self.variables or node.id in _CONSTANTES or node.id in _FUNCIONES:
                return node
            raise ValueError(f"Nombre no permitido en la expresión: '{node.id}'")
        if isinstance(node, ast.Call) and not node.keywords and len(node.args) == 1:
            func = self.visit(node.func)
            if isinstance(func, ast.Name) and func.id in _FUNCIONES:
                node.func, node.args = func, [self.visit(node.args[0])]
                return node
        raise ValueError("La expresión contiene elementos no permitidos")


def _compilar(expr: str, variables: tuple) -> Callable[..., float]:
    """Convierte una expresión en texto en una función numérica controlada."""
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("La función debe ser un texto no vacío")
    if len(expr) > 500:
        raise ValueError("La expresión es demasiado larga (máximo 500 caracteres)")
    try:
        arbol = ast.parse(expr.strip().replace("^", "**"), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Sintaxis inválida en '{expr}' (use * para multiplicar)") from exc
    codigo = compile(_Validador(variables).visit(arbol), "<expr>", "eval")
    entorno = {"__builtins__": {}, **_FUNCIONES, **_CONSTANTES}

    def f(*valores: float) -> float:
        locales = {n: np.float64(v) for n, v in zip(variables, valores)}
        punto = ", ".join(f"{n}={float(v):.10g}" for n, v in zip(variables, valores))
        try:
            with np.errstate(divide="raise", invalid="raise", over="raise"):
                y = float(eval(codigo, entorno, locales))
        except (ArithmeticError, TypeError) as exc:
            raise ValueError(f"'{expr}' no se puede evaluar en {punto}: "
                             "división entre cero, fuera de dominio o desbordamiento") from exc
        if not math.isfinite(y):
            raise ValueError(f"'{expr}' produce un valor no finito en {punto}")
        return y

    return f


def _ejecutar(metodo: str, cuerpo: Callable[[list], object]) -> str:
    """Ejecuta un método y empaqueta resultado o error en el JSON estándar."""
    pasos: list = []
    resultado, error = None, None
    try:
        resultado = cuerpo(pasos)
        json.dumps(resultado, allow_nan=False)   # rechaza NaN e infinito
    except ZeroDivisionError:
        error = "División entre cero"
    except OverflowError:
        error = "Desbordamiento numérico"
    except ValueError as exc:
        error = str(exc)
        if "JSON compliant" in error:
            error = "El resultado no es finito (divergencia o desbordamiento)"
    except Exception as exc:                     # ninguna excepción sale al backend
        error = f"{type(exc).__name__}: {exc}"
    if error is not None:
        resultado = None
    return json.dumps({"metodo": metodo, "exito": error is None, "resultado": resultado,
                       "procedimiento": pasos, "error": error}, ensure_ascii=False)


def _finitos(*valores: float) -> None:
    if not all(math.isfinite(float(v)) for v in valores):
        raise ValueError("Todos los valores numéricos deben ser finitos")


def _entero(v: int, nombre: str, minimo: int, maximo: int) -> int:
    if float(v) != int(v) or not minimo <= int(v) <= maximo:
        raise ValueError(f"{nombre} debe ser un entero entre {minimo} y {maximo}")
    return int(v)


def _criterio(tol: float, max_iter: int) -> int:
    _finitos(tol)
    if tol <= 0:
        raise ValueError("La tolerancia debe ser positiva")
    return _entero(max_iter, "max_iter", 1, _MAX_ITER)


def _vector(v: list, nombre: str) -> np.ndarray:
    a = np.array(v, dtype=float)
    if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f"{nombre} debe ser una lista no vacía de números finitos")
    return a


def _sistema(A: list, b: list) -> tuple:
    if not isinstance(A, (list, np.ndarray)) or len(A) == 0 or any(
            not isinstance(f, (list, np.ndarray)) or len(f) != len(A) for f in A):
        raise ValueError("A debe ser una matriz cuadrada dada como lista de filas")
    M, v = np.array(A, dtype=float), _vector(b, "b")
    if M.ndim != 2 or M.shape[0] != M.shape[1] or M.shape[0] != v.size:
        raise ValueError("A debe ser cuadrada (n x n) y b debe tener n elementos")
    if v.size > _MAX_N or not np.all(np.isfinite(M)):
        raise ValueError(f"A debe tener valores finitos y n <= {_MAX_N}")
    return M, v


def _puntos(x: list, y: list, minimo: int = 2, distintos: bool = True) -> tuple:
    xa, ya = _vector(x, "x"), _vector(y, "y")
    if xa.size != ya.size or not minimo <= xa.size <= 200:
        raise ValueError(f"x e y deben tener igual longitud, entre {minimo} y 200")
    if distintos and np.unique(xa).size != xa.size:
        raise ValueError("Los valores de x no deben repetirse (división entre cero)")
    return xa, ya


def _fmt(v) -> str:
    return "[" + ", ".join(f"{float(t):.8g}" for t in v) + "]"


# --- formato tabular del procedimiento: columnas alineadas, una fila por paso
def _c(v, w: int = 13) -> str:
    if isinstance(v, (int, np.integer)):
        return f"{int(v):>{w}d}"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):>{w}.8g}"
    return f"{str(v):>{w}}"


def _fila(*valores, w: int = 13) -> str:
    return " | ".join(_c(v, w) for v in valores)


def _enc(p: list, *nombres: str, w: int = 13) -> None:
    p.append(" | ".join(f"{n:>{w}}" for n in nombres))
    p.append("-+-".join("-" * w for _ in nombres))


def _orden_observado(errores: list):
    """Orden p ≈ ln(e_k+1/e_k)/ln(e_k/e_k-1) con los últimos tres errores."""
    e = [t for t in errores if t > 1e-12]
    if len(e) < 3 or e[-3] == e[-2]:
        return None
    try:
        return math.log(e[-1] / e[-2]) / math.log(e[-2] / e[-3])
    except (ValueError, ZeroDivisionError):
        return None


# ------------------------------------------------- errores y punto flotante
def error_absoluto_relativo(valor_real: float, valor_aproximado: float) -> str:
    """Calcula el error absoluto, relativo y porcentual de una aproximación.

    Cuándo aplica: se conoce el valor verdadero (o de referencia) y se quiere
    medir la calidad de una aproximación.
    Condiciones: ambos valores finitos y valor_real distinto de 0 (el error
    relativo no existe si el valor real es 0).

    Args:
        valor_real: valor exacto o de referencia.
        valor_aproximado: valor obtenido por medición o cálculo.

    Returns:
        JSON; resultado es un dict con error_absoluto, error_relativo,
        error_porcentual y cifras_significativas (n tal que Er < 5·10^-n;
        None si el error es 0).
        Falla si el valor real es 0 o algún valor no es finito.
    """
    def cuerpo(p):
        _finitos(valor_real, valor_aproximado)
        ea = abs(valor_real - valor_aproximado)
        p.append(f"Ea = |valor real - valor aprox.| = |{valor_real} - {valor_aproximado}| = {ea:.10g}")
        if valor_real == 0:
            raise ValueError("El error relativo no está definido si el valor real es 0")
        er = ea / abs(valor_real)
        cs = max(0, math.floor(-math.log10(2 * er))) if er > 0 else None
        p.append(f"Er = Ea / |valor real| = {er:.10g}")
        p.append(f"E% = Er · 100 = {er * 100:.10g} %")
        p.append("Cifras significativas correctas (Er < 5·10^-n): "
                 + ("exactas (error 0)" if cs is None else f"n = {cs}"))
        return {"error_absoluto": ea, "error_relativo": er, "error_porcentual": er * 100,
                "cifras_significativas": cs}
    return _ejecutar("Error absoluto y relativo", cuerpo)


def redondeo_truncamiento(valor: float, cifras: int, tipo: str = "decimales") -> str:
    """Redondea y trunca un número y compara el error de ambas operaciones.

    Cuándo aplica: estudio de aritmética con precisión limitada. El redondeo
    usa "mitad hacia arriba" (alejándose de cero) sobre la escritura decimal
    del número; el truncamiento corta sin redondear.
    Condiciones: valor finito; 0-15 cifras decimales o 1-15 significativas.

    Args:
        valor: número a procesar.
        cifras: cantidad de cifras a conservar.
        tipo: "decimales" o "significativas".

    Returns:
        JSON; resultado es un dict con redondeado, truncado, error_redondeo,
        error_truncamiento (absolutos) y sus errores relativos
        (None si valor es 0).
        Falla si tipo o cifras son inválidos.
    """
    def cuerpo(p):
        _finitos(valor)
        if tipo not in ("decimales", "significativas"):
            raise ValueError('tipo debe ser "decimales" o "significativas"')
        n = _entero(cifras, "cifras", 0 if tipo == "decimales" else 1, 15)
        d = Decimal(repr(float(valor)))
        exp = -n if tipo == "decimales" else (d.adjusted() - n + 1 if d else 0)
        with localcontext() as ctx:
            ctx.prec = 400
            q = Decimal(1).scaleb(exp)
            r = d.quantize(q, rounding=ROUND_HALF_UP)
            t = d.quantize(q, rounding=ROUND_DOWN)
            er, et = float(abs(d - r)), float(abs(d - t))
        rel = lambda e: e / abs(float(d)) if d != 0 else None
        _enc(p, "operacion", "resultado", "error_abs", "error_rel", w=14)
        p.append(_fila("original", str(d), "-", "-", w=14))
        p.append(_fila("redondeo", str(r), er, rel(er) if d else "-", w=14))
        p.append(_fila("truncamiento", str(t), et, rel(et) if d else "-", w=14))
        p.append(f"Se conservan {n} cifras {tipo}; cota teórica del error: "
                 f"redondeo ≤ 0.5·10^{exp}, truncamiento < 10^{exp}")
        return {"redondeado": float(r), "truncado": float(t),
                "error_redondeo": er, "error_truncamiento": et,
                "error_relativo_redondeo": rel(er), "error_relativo_truncamiento": rel(et)}
    return _ejecutar("Redondeo y truncamiento", cuerpo)


def propagacion_errores(fxy: str, x: float, y: float, dx: float, dy: float) -> str:
    """Estima la propagación del error en z = f(x, y) a primer orden.

    Cuándo aplica: x e y tienen incertidumbres pequeñas y f es derivable en
    (x, y): dz ≈ |∂f/∂x|·dx + |∂f/∂y|·dy (cota máxima, errores no
    independientes). Las derivadas se aproximan con diferencias centrales.
    Condiciones: f evaluable en (x, y) y cerca de él; dx, dy >= 0.

    Args:
        fxy: expresión en x e y, por ejemplo "x*y + sin(x)". Si solo depende
            de x, use y=0 y dy=0.
        x: valor medido de x.
        y: valor medido de y.
        dx: error absoluto de x (>= 0).
        dy: error absoluto de y (>= 0).

    Returns:
        JSON; resultado es un dict con valor, error_absoluto,
        error_relativo (None si el valor es 0), intervalo [z-dz, z+dz] y
        contribuciones por variable.
        Falla si la expresión es inválida o no se puede evaluar.
    """
    def cuerpo(p):
        _finitos(x, y, dx, dy)
        if dx < 0 or dy < 0:
            raise ValueError("dx y dy no pueden ser negativos")
        f = _compilar(fxy, ("x", "y"))
        z = f(x, y)
        p.append(f"z = f({x}, {y}) = {z:.10g}")
        _enc(p, "variable", "valor", "error", "df/dvar", "|df/dvar|·err", w=14)
        contrib, total = {}, 0.0
        for nombre, valor, delta, i in (("x", x, dx, 0), ("y", y, dy, 1)):
            punto = [x, y]
            h = 1e-6 * max(1.0, abs(punto[i]))
            mas, menos = list(punto), list(punto)
            mas[i] += h
            menos[i] -= h
            der = (f(*mas) - f(*menos)) / (2 * h) if delta else 0.0
            contrib[nombre] = abs(der) * delta
            total += contrib[nombre]
            p.append(_fila(nombre, valor, delta, der, contrib[nombre], w=14))
        rel = total / abs(z) if z != 0 else None
        p.append(f"dz ≈ {total:.10g}; z = {z:.10g} ± {total:.6g}"
                 + (f"; error relativo ≈ {rel:.6g}" if rel is not None else ""))
        return {"valor": z, "error_absoluto": total, "error_relativo": rel,
                "intervalo": [z - total, z + total], "contribuciones": contrib}
    return _ejecutar("Propagación de errores", cuerpo)


def ieee754(valor: float, precision: int = 64) -> str:
    """Muestra la representación IEEE 754 de un número.

    Cuándo aplica: analizar cómo se almacena un real en precisión simple
    (32 bits) o doble (64 bits) y cuánto error introduce.
    Condiciones: valor finito; precision 32 o 64. En 32 bits un valor fuera
    de rango se almacena como infinito y se reporta como error.

    Args:
        valor: número finito a representar.
        precision: 32 (simple) o 64 (doble).

    Returns:
        JSON; resultado es un dict con signo, exponente, mantisa,
        hexadecimal, clase (normal/subnormal/cero), valor_almacenado,
        error_representacion (absoluto, respecto al float de 64 bits
        recibido) y epsilon_maquina.
        Falla si precision no es 32 o 64 o el valor desborda.
    """
    def cuerpo(p):
        _finitos(valor)
        if precision not in (32, 64):
            raise ValueError("precision debe ser 32 o 64")
        formato, ne, nm = (">f", 8, 23) if precision == 32 else (">d", 11, 52)
        try:
            crudo = struct.pack(formato, float(valor))
        except OverflowError:
            raise ValueError("El valor excede el rango representable en esa precisión")
        bits = format(int.from_bytes(crudo, "big"), f"0{precision}b")
        s, e, m = bits[0], bits[1:1 + ne], bits[1 + ne:]
        guardado = struct.unpack(formato, crudo)[0]
        sesgo, ev = 2 ** (ne - 1) - 1, int(e, 2)
        clase = "normal" if ev else ("subnormal" if "1" in m else "cero")
        real = ev - sesgo if ev else 1 - sesgo
        err = abs(float(valor) - guardado)
        p.append(f"Campo     | bits{'':>{max(ne, nm) - 4}} | interpretación")
        p.append(f"signo     | {s} | {'negativo' if s == '1' else 'positivo'}")
        p.append(f"exponente | {e} | {ev} - sesgo {sesgo} = {real} ({clase})")
        p.append(f"mantisa   | {m} | {'1.' if ev else '0.'}m")
        p.append(f"Valor almacenado = {Decimal(guardado)}")
        p.append(f"Error de representación = {err:.6g}; épsilon de máquina = {2.0 ** -nm:.6g}")
        return {"signo": s, "exponente": e, "mantisa": m, "hexadecimal": crudo.hex().upper(),
                "clase": clase, "valor_almacenado": guardado,
                "error_representacion": err, "epsilon_maquina": 2.0 ** -nm}
    return _ejecutar("Representación IEEE 754", cuerpo)


# ------------------------------------------------------------------- raíces
def biseccion(fx: str, a: float, b: float, tol: float = 1e-6, max_iter: int = 100) -> str:
    """Halla una raíz por bisección.

    Cuándo aplica: f continua en [a, b] con f(a)·f(b) < 0 (signos opuestos);
    es lento pero siempre converge. La continuidad la debe garantizar el
    usuario: en una discontinuidad con cambio de signo (p. ej. 1/x) el
    método converge a ella sin ser raíz.
    Convergencia: lineal, el intervalo se reduce a la mitad por iteración;
    n ≥ log2((b-a)/tol).

    Args:
        fx: expresión en x, por ejemplo "x^3 - x - 2".
        a: extremo izquierdo.
        b: extremo derecho (b > a).
        tol: tolerancia positiva para el semiancho del intervalo.
        max_iter: máximo de iteraciones (1-1000).

    Returns:
        JSON; resultado es la raíz aproximada.
        Falla si a >= b, si f(a) y f(b) tienen el mismo signo, si f no se
        puede evaluar (dominio, división entre cero) o si no converge en
        max_iter iteraciones.
    """
    def cuerpo(p):
        n = _criterio(tol, max_iter)
        _finitos(a, b)
        if a >= b:
            raise ValueError("Intervalo inválido: se requiere a < b")
        f = _compilar(fx, ("x",))
        izq, der, fi, fd = float(a), float(b), f(a), f(b)
        if fi == 0 or fd == 0:
            raiz = izq if fi == 0 else der
            p.append(f"La raíz está en un extremo: {raiz}")
            return raiz
        if (fi > 0) == (fd > 0):
            raise ValueError("Intervalo inválido: f(a) y f(b) tienen el mismo signo")
        previstas = max(0, math.ceil(math.log2((der - izq) / tol)))
        p.append(f"Iteraciones previstas a priori: n ≥ log2((b-a)/tol) = {previstas}")
        _enc(p, "iter", "a", "b", "c", "f(c)", "cota_error")
        for k in range(1, n + 1):
            c = izq + (der - izq) / 2
            fc, cota = f(c), (der - izq) / 2
            p.append(_fila(k, izq, der, c, fc, cota))
            if fc == 0 or cota <= tol:
                p.append(f"Raíz ≈ {c:.12g}; |f(c)| = {abs(fc):.3g}; "
                         f"error ≤ {cota:.3g} (convergencia lineal, factor 1/2)")
                return c
            if (fi > 0) != (fc > 0):
                der = c
            else:
                izq, fi = c, fc
        raise ValueError(f"No convergió en {n} iteraciones (cota actual {(der - izq) / 2:.3g})")
    return _ejecutar("Bisección", cuerpo)


def newton_raphson(fx: str, x0: float, dfx: str = "", tol: float = 1e-6,
                   max_iter: int = 50) -> str:
    """Halla una raíz con Newton-Raphson: x_{k+1} = x_k - f(x_k)/f'(x_k).

    Cuándo aplica: f derivable, estimación inicial cercana a la raíz y
    f'(x) distinta de cero en las iteraciones. Se detiene cuando
    |x_nuevo - x| <= tol y |f(x_nuevo)| <= sqrt(tol).
    Convergencia: cuadrática (p = 2) para raíces simples; lineal si la raíz
    es múltiple. Puede divergir u oscilar con un mal x0.

    Args:
        fx: expresión en x, por ejemplo "cos(x) - x".
        x0: estimación inicial.
        dfx: derivada en x (opcional); si es "" se usa diferencia central.
        tol: tolerancia positiva.
        max_iter: máximo de iteraciones (1-1000).

    Returns:
        JSON; resultado es la raíz aproximada. El procedimiento incluye el
        orden de convergencia observado.
        Falla si f' ≈ 0 (división entre cero), si f no se puede evaluar
        (dominio) o si no converge en max_iter iteraciones.
    """
    def cuerpo(p):
        n = _criterio(tol, max_iter)
        _finitos(x0)
        f = _compilar(fx, ("x",))
        df = _compilar(dfx, ("x",)) if dfx and dfx.strip() else None
        x = float(x0)
        if f(x) == 0:
            p.append("x0 ya es raíz")
            return x
        errores = []
        _enc(p, "iter", "x_k", "f(x_k)", "f'(x_k)", "x_k+1", "|dx|")
        for k in range(1, n + 1):
            fv = f(x)
            if df:
                d = df(x)
            else:
                h = 1e-6 * max(1.0, abs(x))
                d = (f(x + h) - f(x - h)) / (2 * h)
            if abs(d) < 1e-14:
                raise ValueError(f"Derivada nula o casi nula en x={x:.10g}")
            nuevo = x - fv / d
            e = abs(nuevo - x)
            p.append(_fila(k, x, fv, d, nuevo, e))
            errores.append(e)
            x = nuevo
            if f(x) == 0 or (e <= tol and abs(f(x)) <= math.sqrt(tol)):
                o = _orden_observado(errores)
                p.append(f"Raíz ≈ {x:.12g}; |f(x)| = {abs(f(x)):.3g}; error estimado ≈ {e:.3g}"
                         + (f"; orden observado p ≈ {o:.2f} (teórico 2)" if o else ""))
                return x
        raise ValueError(f"No convergió en {n} iteraciones (último |dx| = {errores[-1]:.3g})")
    return _ejecutar("Newton-Raphson", cuerpo)


# --------------------------------------------------------- sistemas lineales
def eliminacion_gaussiana(A: list[list[float]], b: list[float]) -> str:
    """Resuelve A x = b por eliminación gaussiana con pivoteo parcial.

    Cuándo aplica: sistemas cuadrados con solución única (A no singular).
    Costo O(n³). El pivoteo parcial evita pivotes pequeños que amplifican el
    error de redondeo.
    Condiciones: A es n x n (n <= 50) con valores finitos y b tiene n
    elementos.

    Args:
        A: matriz n x n como lista de filas, por ejemplo [[2, 1], [1, 3]].
        b: términos independientes, lista de n números.

    Returns:
        JSON; resultado es el vector solución. El procedimiento incluye
        determinante, residuo ||Ax-b||∞ y número de condición (norma ∞), con
        aviso si el sistema está mal condicionado (cond > 1e10).
        Falla si la matriz es singular o casi singular, o si las
        dimensiones son inválidas.
    """
    def cuerpo(p):
        M, v = _sistema(A, b)
        n = v.size
        Ab = np.column_stack((M, v))
        escala = np.max(np.abs(M))
        pivotes, signo = [], 1
        _enc(p, "paso", "operacion", "multiplicador", "fila_resultante", w=16)
        for k in range(n):
            piv = k + int(np.argmax(np.abs(Ab[k:, k])))
            if abs(Ab[piv, k]) <= _EPS * escala:
                raise ValueError("Matriz singular o casi singular")
            if piv != k:
                Ab[[k, piv]] = Ab[[piv, k]]
                signo = -signo
                p.append(_fila(k + 1, f"F{k+1}<->F{piv+1}", "-", "-", w=16))
            pivotes.append(Ab[k, k])
            for i in range(k + 1, n):
                m = Ab[i, k] / Ab[k, k]
                Ab[i, k:] -= m * Ab[k, k:]
                Ab[i, k] = 0.0
                p.append(_fila(k + 1, f"F{i+1}-=m*F{k+1}", m, _fmt(Ab[i]), w=16))
        x = np.zeros(n)
        for i in range(n - 1, -1, -1):
            x[i] = (Ab[i, n] - Ab[i, i+1:n] @ x[i+1:]) / Ab[i, i]
            p.append(f"Sustitución regresiva: x{i+1} = {x[i]:.10g}")
        det = signo * float(np.prod(pivotes))
        res = float(np.max(np.abs(M @ x - v)))
        cond = float(np.linalg.cond(M, np.inf))
        p.append(f"det(A) = {det:.10g}; residuo ||Ax-b||∞ = {res:.3g}; cond∞(A) = {cond:.3g}")
        if cond > 1e10:
            p.append("Aviso: sistema mal condicionado; los dígitos finales pueden no ser fiables")
        return x.tolist()
    return _ejecutar("Eliminación gaussiana con pivoteo parcial", cuerpo)


def factorizacion_lu(A: list[list[float]], b: list[float]) -> str:
    """Factoriza P A = L U (Doolittle con pivoteo parcial) y resuelve A x = b.

    Cuándo aplica: matrices cuadradas no singulares; útil cuando se
    reutiliza A con varios b. Costo O(n³) la factorización y O(n²) cada
    resolución. L tiene diagonal unitaria.
    Condiciones: A es n x n (n <= 50) con valores finitos y b tiene n
    elementos.

    Args:
        A: matriz n x n como lista de filas.
        b: términos independientes, lista de n números.

    Returns:
        JSON; resultado es un dict con P, L, U, y, x y metricas
        (error_factorizacion ||PA-LU||∞, residuo ||Ax-b||∞, determinante y
        condicion_inf).
        Falla si la matriz es singular o casi singular, o si las
        dimensiones son inválidas.
    """
    def cuerpo(p):
        U, v = _sistema(A, b)
        A0 = U.copy()
        n = v.size
        L, P = np.zeros((n, n)), np.eye(n)
        escala = np.max(np.abs(U))
        cambios = 0
        _enc(p, "k", "operacion", "L[i,k]", "fila_i_de_U", w=16)
        for k in range(n):
            piv = k + int(np.argmax(np.abs(U[k:, k])))
            if abs(U[piv, k]) <= _EPS * escala:
                raise ValueError("Matriz singular o casi singular")
            if piv != k:
                for X in (U, P, L):
                    X[[k, piv]] = X[[piv, k]]
                cambios += 1
                p.append(_fila(k + 1, f"F{k+1}<->F{piv+1}", "-", "-", w=16))
            for i in range(k + 1, n):
                L[i, k] = U[i, k] / U[k, k]
                U[i, k:] -= L[i, k] * U[k, k:]
                U[i, k] = 0.0
                p.append(_fila(k + 1, f"F{i+1}-=L*F{k+1}", L[i, k], _fmt(U[i]), w=16))
        L += np.eye(n)
        pb = P @ v
        y, x = np.zeros(n), np.zeros(n)
        for i in range(n):
            y[i] = pb[i] - L[i, :i] @ y[:i]
        p.append(f"Sustitución progresiva L y = P b -> y = {_fmt(y)}")
        for i in range(n - 1, -1, -1):
            x[i] = (y[i] - U[i, i+1:] @ x[i+1:]) / U[i, i]
        p.append(f"Sustitución regresiva U x = y -> x = {_fmt(x)}")
        err = float(np.max(np.abs(P @ A0 - L @ U)))
        res = float(np.max(np.abs(A0 @ x - v)))
        det = (-1) ** cambios * float(np.prod(np.diag(U)))
        cond = float(np.linalg.cond(A0, np.inf))
        p.append(f"||PA-LU||∞ = {err:.3g}; residuo ||Ax-b||∞ = {res:.3g}; "
                 f"det(A) = {det:.10g}; cond∞(A) = {cond:.3g}")
        if cond > 1e10:
            p.append("Aviso: sistema mal condicionado; los dígitos finales pueden no ser fiables")
        return {"P": P.tolist(), "L": L.tolist(), "U": U.tolist(),
                "y": y.tolist(), "x": x.tolist(),
                "metricas": {"error_factorizacion": err, "residuo": res,
                             "determinante": det, "condicion_inf": cond}}
    return _ejecutar("Factorización LU", cuerpo)


def _iterativo(nombre: str, seidel: bool, A, b, x0, tol, max_iter) -> str:
    def cuerpo(p):
        n_it = _criterio(tol, max_iter)
        M, v = _sistema(A, b)
        n = v.size
        x = np.zeros(n) if x0 is None or len(x0) == 0 else _vector(x0, "x0")
        if x.size != n:
            raise ValueError("x0 debe tener n elementos")
        d = np.diag(M)
        if np.any(d == 0):
            raise ValueError("Hay un cero en la diagonal (división entre cero); reordene las filas")
        dom = np.all(2 * np.abs(d) > np.sum(np.abs(M), axis=1))
        if seidel:
            T = np.linalg.solve(np.tril(M), -np.triu(M, 1))
        else:
            T = np.eye(n) - M / d[:, None]
        rho = float(np.max(np.abs(np.linalg.eigvals(T))))
        p.append(("Matriz estrictamente diagonal dominante: convergencia garantizada" if dom
                  else "Aviso: no es estrictamente diagonal dominante; la convergencia no está garantizada")
                 + f". Radio espectral de la iteración ρ = {rho:.6g}"
                 + (" (converge para todo x0)" if rho < 1 else " (ρ ≥ 1: no converge)"))
        _enc(p, "iter", "error_dx", "error_estim", "residuo")
        for k in range(1, n_it + 1):
            anterior = x.copy()
            nuevo = x.copy()
            for i in range(n):
                base = nuevo if seidel else anterior
                nuevo[i] = (v[i] - M[i] @ base + M[i, i] * base[i]) / M[i, i]
            if not np.all(np.isfinite(nuevo)):
                raise ValueError(f"El método diverge (ρ = {rho:.4g})")
            x = nuevo
            e = float(np.max(np.abs(x - anterior)))
            r = float(np.max(np.abs(M @ x - v)))
            est = rho / (1 - rho) * e if rho < 1 else "-"
            p.append(_fila(k, e, est, r) + " | x=" + _fmt(x))
            if e <= tol and r <= math.sqrt(tol) * max(1.0, float(np.max(np.abs(v)))):
                p.append(f"Convergió en {k} iteraciones; residuo ||Ax-b||∞ = {r:.3g}")
                return x.tolist()
        raise ValueError(f"No convergió en {n_it} iteraciones (radio espectral ρ = {rho:.4g})")
    return _ejecutar(nombre, cuerpo)


def jacobi(A: list[list[float]], b: list[float], x0: list[float] = None,
           tol: float = 1e-6, max_iter: int = 100) -> str:
    """Resuelve A x = b con la iteración de Jacobi (usa solo valores previos).

    Cuándo aplica: sistemas grandes o dispersos con diagonal no nula.
    Converge para todo x0 si y solo si el radio espectral ρ de la matriz de
    iteración es < 1; basta con que A sea estrictamente diagonal dominante.
    Convergencia: lineal con razón ρ.
    Condiciones: A n x n (n <= 50), sin ceros en la diagonal.

    Args:
        A: matriz n x n como lista de filas.
        b: lista de n términos independientes.
        x0: vector inicial de n elementos; None o [] equivale a ceros.
        tol: tolerancia (norma infinito del cambio y residuo pequeño).
        max_iter: máximo de iteraciones (1-1000).

    Returns:
        JSON; resultado es el vector solución. El procedimiento incluye ρ,
        error del paso, cota de error estimada ρ/(1-ρ)·||Δx|| y residuo.
        Falla si hay ceros en la diagonal, diverge o no converge en
        max_iter iteraciones.
    """
    return _iterativo("Jacobi", False, A, b, x0, tol, max_iter)


def gauss_seidel(A: list[list[float]], b: list[float], x0: list[float] = None,
                 tol: float = 1e-6, max_iter: int = 100) -> str:
    """Resuelve A x = b con Gauss-Seidel (usa valores ya actualizados).

    Cuándo aplica: igual que Jacobi; suele converger más rápido. Converge si
    A es estrictamente diagonal dominante o simétrica definida positiva (o
    si ρ < 1). Convergencia: lineal con razón ρ.
    Condiciones: A n x n (n <= 50), sin ceros en la diagonal.

    Args:
        A: matriz n x n como lista de filas.
        b: lista de n términos independientes.
        x0: vector inicial de n elementos; None o [] equivale a ceros.
        tol: tolerancia (norma infinito del cambio y residuo pequeño).
        max_iter: máximo de iteraciones (1-1000).

    Returns:
        JSON; resultado es el vector solución. El procedimiento incluye ρ,
        error del paso, cota de error estimada y residuo.
        Falla si hay ceros en la diagonal, diverge o no converge en
        max_iter iteraciones.
    """
    return _iterativo("Gauss-Seidel", True, A, b, x0, tol, max_iter)


# --------------------------------------------------- interpolación y ajuste
def lagrange(x: list[float], y: list[float], xp: float) -> str:
    """Interpola con el polinomio de Lagrange en un punto.

    Cuándo aplica: pocos puntos (grado n-1 con n nodos) y abscisas distintas.
    Con muchos nodos equiespaciados aparece el fenómeno de Runge, y fuera de
    [min x, max x] es extrapolación (poco fiable).
    Error teórico: f^(n)(ξ)/n! · ∏(xp - x_i); el procedimiento reporta el
    factor ∏(xp - x_i).

    Args:
        x: abscisas, por ejemplo [0, 1, 2].
        y: ordenadas, misma longitud que x (2 a 200 puntos).
        xp: punto donde evaluar.

    Returns:
        JSON; resultado es P(xp).
        Falla si hay abscisas repetidas (división entre cero) o las listas
        son inválidas.
    """
    def cuerpo(p):
        xa, ya = _puntos(x, y)
        _finitos(xp)
        total, omega = 0.0, float(np.prod(xp - xa))
        _enc(p, "i", "x_i", "y_i", "L_i(xp)", "y_i*L_i(xp)")
        for i in range(xa.size):
            L = 1.0
            for j in range(xa.size):
                if j != i:
                    L *= float((xp - xa[j]) / (xa[i] - xa[j]))
            total += L * float(ya[i])
            p.append(_fila(i, xa[i], ya[i], L, L * float(ya[i])))
        p.append(f"P({xp}) = {total:.10g}; factor de error ∏(xp-x_i) = {omega:.6g}")
        if not xa.min() <= xp <= xa.max():
            p.append("Aviso: xp está fuera del rango de datos (extrapolación)")
        return total
    return _ejecutar("Interpolación de Lagrange", cuerpo)


def newton_diferencias_divididas(x: list[float], y: list[float], xp: float) -> str:
    """Interpola con el polinomio de Newton en diferencias divididas.

    Cuándo aplica: abscisas distintas, igualmente espaciadas o no; permite
    agregar nodos reutilizando los coeficientes. Mismo polinomio que
    Lagrange. Error teórico: f^(n)(ξ)/n! · ∏(xp - x_i).

    Args:
        x: abscisas.
        y: ordenadas, misma longitud que x (2 a 200 puntos).
        xp: punto donde evaluar.

    Returns:
        JSON; resultado es un dict con valor, coeficientes, tabla
        (triangular, fila i: f[x_i], f[x_i,x_i+1], ...) y factor_error
        (∏(xp - x_i)).
        Falla si hay abscisas repetidas o las listas son inválidas.
    """
    def cuerpo(p):
        xa, ya = _puntos(x, y)
        _finitos(xp)
        n = xa.size
        cols = [ya.copy()]
        for k in range(1, n):
            c = cols[-1]
            cols.append((c[1:] - c[:-1]) / (xa[k:] - xa[:-k]))
        coef = [float(c[0]) for c in cols]
        tabla = [[float(cols[k][i]) for k in range(n - i)] for i in range(n)]
        _enc(p, "i", "x_i", *[f"orden_{k}" for k in range(n)])
        for i in range(n):
            p.append(_fila(i, xa[i], *tabla[i], *["" for _ in range(i)]))
        valor, prod = 0.0, 1.0
        for k, c in enumerate(coef):
            valor += c * prod
            prod *= float(xp - xa[k])
        p.append("Coeficientes (diagonal superior): " + _fmt(coef))
        p.append(f"P({xp}) = {valor:.10g}; factor de error ∏(xp-x_i) = {prod:.6g}")
        if not xa.min() <= xp <= xa.max():
            p.append("Aviso: xp está fuera del rango de datos (extrapolación)")
        return {"valor": valor, "coeficientes": coef, "tabla": tabla, "factor_error": prod}
    return _ejecutar("Interpolación de Newton (diferencias divididas)", cuerpo)


def minimos_cuadrados(x: list[float], y: list[float], grado: int = 1) -> str:
    """Ajusta un polinomio por mínimos cuadrados.

    Cuándo aplica: datos con ruido; se necesitan al menos grado+1 abscisas
    distintas. Minimiza la suma de cuadrados de los residuos (no pasa por
    todos los puntos). Se resuelve con SVD (lstsq), más estable que las
    ecuaciones normales.
    Condiciones: 1 a 200 puntos; grado entre 0 y 10. Con grados altos la
    matriz de Vandermonde se mal condiciona.

    Args:
        x: abscisas (pueden repetirse).
        y: ordenadas, misma longitud que x.
        grado: grado del polinomio (1 = recta), entre 0 y 10.

    Returns:
        JSON; resultado es un dict con coeficientes [a0, a1, ...] (potencias
        crecientes), sse, rmse, r2 (None si y es constante), residuos y
        tabla (x, y, ajuste, residuo por punto).
        Falla si faltan abscisas distintas para ese grado (sistema singular).
    """
    def cuerpo(p):
        xa, ya = _puntos(x, y, minimo=1, distintos=False)
        g = _entero(grado, "grado", 0, 10)
        V = np.vander(xa, g + 1, increasing=True)
        if np.linalg.matrix_rank(V) < g + 1:
            raise ValueError("Sistema singular: faltan valores distintos de x para ese grado "
                             "o los datos están mal escalados")
        coef = np.linalg.lstsq(V, ya, rcond=None)[0]
        ajuste = V @ coef
        res = ya - ajuste
        sse = float(res @ res)
        rmse = math.sqrt(sse / xa.size)
        sst = float(np.sum((ya - ya.mean()) ** 2))
        r2 = 1 - sse / sst if sst > 0 else None
        cond = float(np.linalg.cond(V))
        p.append("Ecuaciones normales (AᵀA | Aᵀy):")
        for fila, rhs in zip(V.T @ V, V.T @ ya):
            p.append("  " + _fmt(fila) + " | " + f"{float(rhs):.8g}")
        p.append("Coeficientes (resueltos por SVD): "
                 + ", ".join(f"a{i} = {c:.10g}" for i, c in enumerate(coef)))
        _enc(p, "i", "x_i", "y_i", "ajuste", "residuo")
        for i in range(xa.size):
            p.append(_fila(i, xa[i], ya[i], ajuste[i], res[i]))
        p.append(f"SSE = {sse:.6g}; RMSE = {rmse:.6g}; "
                 f"R² = {'no definido' if r2 is None else f'{r2:.8g}'}; cond(V) = {cond:.3g}")
        if cond > 1e8:
            p.append("Aviso: Vandermonde mal condicionada; reduzca el grado o centre/escale x")
        tabla = [{"x": float(xa[i]), "y": float(ya[i]), "ajuste": float(ajuste[i]),
                  "residuo": float(res[i])} for i in range(xa.size)]
        return {"coeficientes": coef.tolist(), "sse": sse, "rmse": rmse, "r2": r2,
                "residuos": res.tolist(), "tabla": tabla}
    return _ejecutar("Mínimos cuadrados", cuerpo)


# ------------------------------------------------- integración y derivación
def _regla(f: Callable[[float], float], a: float, b: float, m: int, regla: str,
           p: list = None) -> tuple:
    """Aplica una regla compuesta de m subintervalos; devuelve (integral, h)."""
    h = (b - a) / m
    if p is not None:
        p.append(f"h = (b - a)/n = {h:.10g}")
        _enc(p, "i", "x_i", "f(x_i)", "peso")
    suma = 0.0
    for i in range(m + 1):
        xi = b if i == m else a + i * h
        if i in (0, m):
            w = 1
        elif regla == "trapecio":
            w = 2
        elif regla == "1/3":
            w = 4 if i % 2 else 2
        else:
            w = 2 if i % 3 == 0 else 3
        fi = f(xi)
        suma += w * fi
        if p is not None:
            p.append(_fila(i, xi, fi, w))
    factor = {"trapecio": h / 2, "1/3": h / 3, "3/8": 3 * h / 8}[regla]
    if p is not None:
        p.append(f"Integral ≈ {factor:.10g} · {suma:.10g} = {factor * suma:.12g}")
    return factor * suma, h


def _integrar(nombre: str, regla: str, fx: str, a: float, b: float, n: int) -> str:
    def cuerpo(p):
        _finitos(a, b)
        if a >= b:
            raise ValueError("Intervalo inválido: se requiere a < b")
        m = _entero(n, "n", 1, _MAX_PASOS)
        if regla == "1/3" and m % 2:
            raise ValueError("Simpson 1/3 requiere n par")
        if regla == "3/8" and m % 3:
            raise ValueError("Simpson 3/8 requiere n múltiplo de 3")
        f = _compilar(fx, ("x",))
        total, h = _regla(f, a, b, m, regla, p)
        k = 2 if regla == "trapecio" else 4          # orden global del error O(h^k)
        try:                                         # extrapolación de Richardson (n vs 2n)
            doble, _ = _regla(f, a, b, 2 * m, regla)
            dif = doble - total
            p.append(f"Error estimado de I_n ≈ {abs(dif) * 2**k / (2**k - 1):.3g}; "
                     f"de I_2n ≈ {abs(dif) / (2**k - 1):.3g}; "
                     f"valor extrapolado ≈ {doble + dif / (2**k - 1):.12g} (orden O(h^{k}))")
        except ValueError:
            p.append("No se pudo estimar el error (la función no se evalúa en la malla refinada)")
        return total
    return _ejecutar(nombre, cuerpo)


def trapecio(fx: str, a: float, b: float, n: int = 1) -> str:
    """Integra con la regla del trapecio (simple si n=1, compuesta si n>1).

    Cuándo aplica: f continua en [a, b]; exacta para polinomios de grado ≤ 1.
    Error global O(h²) = -(b-a)h²/12 · f''(ξ). Se estima por Richardson
    comparando n con 2n subintervalos.

    Args:
        fx: expresión en x.
        a: límite inferior.
        b: límite superior (b > a).
        n: número de subintervalos (1-10000).

    Returns:
        JSON; resultado es la integral aproximada. El procedimiento incluye
        la tabla de nodos, pesos y el error estimado.
        Falla si a >= b, n es inválido o f no se puede evaluar en algún nodo
        (singularidad, dominio).
    """
    return _integrar("Regla del trapecio", "trapecio", fx, a, b, n)


def simpson(fx: str, a: float, b: float, n: int = 2, regla: str = "1/3") -> str:
    """Integra con Simpson 1/3 o 3/8, simple o compuesto.

    Cuándo aplica: f suave en [a, b]; exacta para polinomios de grado ≤ 3.
    Error global O(h⁴) (f⁗ acotada). Se estima por Richardson (n vs 2n).

    Args:
        fx: expresión en x.
        a: límite inferior.
        b: límite superior (b > a).
        n: subintervalos: par para "1/3" (simple: 2); múltiplo de 3 para
            "3/8" (simple: 3). Máximo 10000.
        regla: "1/3" o "3/8".

    Returns:
        JSON; resultado es la integral aproximada. El procedimiento incluye
        la tabla de nodos, pesos y el error estimado.
        Falla si a >= b, regla inválida, n no cumple la paridad o
        múltiplo exigido, o f no se puede evaluar.
    """
    if regla not in ("1/3", "3/8"):
        def invalida(p):
            raise ValueError('regla debe ser "1/3" o "3/8"')
        return _ejecutar("Simpson", invalida)
    return _integrar(f"Simpson {regla}", regla, fx, a, b, n)


def diferencias_finitas(fx: str, x0: float, h: float = 1e-4, esquema: str = "central",
                        orden: int = 1) -> str:
    """Aproxima la primera o segunda derivada por diferencias finitas.

    Cuándo aplica: f derivable cerca de x0. Adelante y atrás tienen error
    O(h); central tiene error O(h²). Un h muy pequeño amplifica el error de
    redondeo (≈ ε·|f|/h^orden), uno grande el de truncamiento: el óptimo
    suele ser h ≈ ε^(1/3) (central, orden 1).
    Condiciones: h > 0 representable respecto a x0; f definida en los
    puntos de la plantilla.

    Args:
        fx: expresión en x.
        x0: punto de derivación.
        h: paso positivo.
        esquema: "adelante", "atras" o "central".
        orden: 1 (primera derivada) o 2 (segunda).

    Returns:
        JSON; resultado es la derivada aproximada. El procedimiento incluye
        la plantilla, el error estimado por Richardson (h vs h/2) y el error
        de redondeo esperado.
        Falla si h <= 0, esquema u orden inválidos, o f no se puede evaluar
        en la plantilla.
    """
    def cuerpo(p):
        _finitos(x0, h)
        if h <= 0 or x0 + h == x0 or x0 - h == x0:
            raise ValueError("h debe ser positivo y representable respecto a x0")
        k = _entero(orden, "orden", 1, 2)
        tablas = {
            ("adelante", 1): [(1, 1), (0, -1)],
            ("atras", 1): [(0, 1), (-1, -1)],
            ("central", 1): [(1, .5), (-1, -.5)],
            ("adelante", 2): [(2, 1), (1, -2), (0, 1)],
            ("atras", 2): [(0, 1), (-1, -2), (-2, 1)],
            ("central", 2): [(1, 1), (0, -2), (-1, 1)],
        }
        if (esquema, k) not in tablas:
            raise ValueError('esquema debe ser "adelante", "atras" o "central"')
        f = _compilar(fx, ("x",))
        plantilla = tablas[(esquema, k)]

        def derivada(paso, tabla=None):
            suma = 0.0
            for desp, peso in plantilla:
                v = f(x0 + desp * paso)
                suma += peso * v
                if tabla is not None:
                    tabla.append(_fila(desp, x0 + desp * paso, v, peso))
            return suma / paso ** k, suma

        _enc(p, "desplaz", "x", "f(x)", "coeficiente")
        d, suma = derivada(h, p)
        p.append(f"Derivada de orden {k} ≈ {suma:.12g} / h^{k} = {d:.10g}  (h = {h:.3g})")
        q = 2 if esquema == "central" else 1
        try:
            d2, _ = derivada(h / 2)
            dif = d2 - d
            p.append(f"Error estimado de D(h) ≈ {abs(dif) * 2**q / (2**q - 1):.3g}; "
                     f"D(h/2) = {d2:.10g}; extrapolado ≈ {d2 + dif / (2**q - 1):.10g} (orden O(h^{q}))")
        except ValueError:
            p.append("No se pudo estimar el error (f no se evalúa con h/2)")
        ref = max(abs(f(x0 + desp * h)) for desp, _ in plantilla)
        p.append(f"Error de redondeo esperado ≈ {2.2e-16 * ref / h ** k:.3g}")
        return d
    return _ejecutar("Diferencias finitas", cuerpo)


# ---------------------------------------------- ecuaciones diferenciales
# Orden global y límite de estabilidad h·|λ| sobre el eje real negativo
# (y' = λy, λ < 0) para cada esquema.
_ORDEN_PVI = {"euler": 1, "rk4": 4, "ab2": 2}
_LIMITE_ESTAB = {"euler": 2.0, "rk4": 2.785, "ab2": 1.0}


def _marcha(f: Callable[..., float], tipo: str, x0: float, y0: float,
            h: float, m: int) -> tuple:
    """Avanza m pasos; devuelve (xs, ys, pendientes por paso)."""
    xs, ys, info = [float(x0)], [float(y0)], []

    def rk4_paso(x, y):
        k1 = f(x, y)
        k2 = f(x + h / 2, y + h * k1 / 2)
        k3 = f(x + h / 2, y + h * k2 / 2)
        k4 = f(x + h, y + h * k3)
        return y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6, [k1, k2, k3, k4]

    for i in range(m):
        x, y = xs[-1], ys[-1]
        if tipo == "euler":
            k = f(x, y)
            nuevo, ks = y + h * k, [k]
        elif tipo == "rk4" or i == 0:
            nuevo, ks = rk4_paso(x, y)
        else:
            fa, fp = f(x, y), f(xs[-2], ys[-2])
            nuevo, ks = y + h * (3 * fa - fp) / 2, [fa, fp]
        if not math.isfinite(nuevo):
            raise ValueError("La solución diverge (valor no finito)")
        xs.append(float(x0 + (i + 1) * h))
        ys.append(float(nuevo))
        info.append(ks)
    return xs, ys, info


def _edo(nombre: str, tipo: str, fxy: str, x0: float, y0: float, h: float, n: int) -> str:
    def cuerpo(p):
        _finitos(x0, y0, h)
        if h == 0 or x0 + h == x0:
            raise ValueError("El paso h debe ser distinto de cero y representable")
        m = _entero(n, "n", 1, _MAX_PASOS)
        f = _compilar(fxy, ("x", "y"))
        xs, ys, info = _marcha(f, tipo, x0, y0, h, m)
        etiqueta = {"euler": "f(x_n,y_n)", "rk4": "k1,k2,k3,k4", "ab2": "f_n, f_n-1"}[tipo]
        _enc(p, "n", "x_n", "y_n", w=14)
        p[-2] += " | " + etiqueta
        p[-1] += "-+-" + "-" * len(etiqueta)
        p.append(_fila(0, xs[0], ys[0], w=14) + " | -")
        for i in range(m):
            ks = info[i]
            extra = _fmt(ks) + (" (arranque RK4)" if tipo == "ab2" and i == 0 else "")
            p.append(_fila(i + 1, xs[i + 1], ys[i + 1], w=14) + " | " + extra)
        orden = _ORDEN_PVI[tipo]
        metricas = {"orden_global": orden, "h": h, "pasos": m}
        # estabilidad: λ ≈ ∂f/∂y a lo largo de la solución
        try:
            lams = []
            for xv, yv in zip(xs, ys):
                dy = 1e-6 * max(1.0, abs(yv))
                lams.append((f(xv, yv + dy) - f(xv, yv - dy)) / (2 * dy))
            lam = min(lams)
            if lam < 0:
                hl, lim = abs(h) * abs(lam), _LIMITE_ESTAB[tipo]
                metricas.update(lambda_estimado=lam, h_lambda=hl, limite_estabilidad=lim,
                                estable=hl < lim)
                p.append(f"Estabilidad: λ ≈ ∂f/∂y = {lam:.6g}; h|λ| = {hl:.4g} "
                         f"{'<' if hl < lim else '≥'} {lim} (h < {lim}/|λ| = {lim / abs(lam):.4g})"
                         + ("" if hl < lim else " -> ¡paso inestable!"))
            else:
                metricas.update(lambda_estimado=lam, estable=None)
                p.append(f"Estabilidad: λ ≈ ∂f/∂y = {lam:.6g} ≥ 0 (sin decaimiento: "
                         "la cota h < L/|λ| no aplica)")
        except ValueError:
            p.append("Estabilidad: no se pudo estimar ∂f/∂y")
        # error global estimado en y_final por Richardson (h vs h/2)
        try:
            _, ys2, _ = _marcha(f, tipo, x0, y0, h / 2, 2 * m)
            dif = ys2[-1] - ys[-1]
            err = abs(dif) * 2**orden / (2**orden - 1)
            metricas.update(error_estimado_y_final=err, y_final_h_medio=ys2[-1])
            p.append(f"Error global estimado de y({xs[-1]:.6g}) ≈ {err:.3g} "
                     f"(Richardson h vs h/2, orden O(h^{orden})); y con h/2 = {ys2[-1]:.10g}")
        except ValueError:
            p.append("No se pudo estimar el error (la solución con h/2 falla o diverge)")
        p.append(f"y({xs[-1]:.10g}) ≈ {ys[-1]:.12g}")
        tabla = [{"n": i, "x": xs[i], "y": ys[i],
                  "pendientes": None if i == 0 else info[i - 1]} for i in range(m + 1)]
        return {"x": xs, "y": ys, "y_final": ys[-1], "tabla": tabla, "metricas": metricas}
    return _ejecutar(nombre, cuerpo)


def euler(fxy: str, x0: float, y0: float, h: float, n: int) -> str:
    """Resuelve y' = f(x, y), y(x0) = y0, con Euler explícito.

    Cuándo aplica: PVI no rígidos, como primera aproximación o con fines
    didácticos. y_{n+1} = y_n + h·f(x_n, y_n).
    Orden: error local O(h²), global O(h).
    Estabilidad (explícito): para y' = λy con λ < 0 se requiere
    h < 2/|λ|; con pasos mayores la solución oscila y crece. El
    procedimiento estima λ ≈ ∂f/∂y y verifica h|λ| < 2.

    Args:
        fxy: expresión en x e y, por ejemplo "x + y".
        x0: abscisa inicial.
        y0: valor inicial.
        h: tamaño de paso distinto de cero (negativo avanza hacia atrás).
        n: número de pasos (1-10000).

    Returns:
        JSON; resultado es un dict con x, y, y_final, tabla (n, x, y,
        pendientes) y metricas (orden_global, lambda_estimado, h_lambda,
        limite_estabilidad, estable, error_estimado_y_final por Richardson).
        Falla si h es 0, la expresión es inválida, f no se puede evaluar o
        la solución diverge (valor no finito).
    """
    return _edo("Euler", "euler", fxy, x0, y0, h, n)


def rk4(fxy: str, x0: float, y0: float, h: float, n: int) -> str:
    """Resuelve y' = f(x, y), y(x0) = y0, con Runge-Kutta clásico de orden 4.

    Cuándo aplica: PVI no rígidos que requieren buena precisión; cuatro
    evaluaciones de f por paso.
    Orden: error local O(h⁵), global O(h⁴).
    Estabilidad (explícito): para y' = λy con λ < 0, h|λ| < 2.785
    (≈ h < 2.785/|λ|); en problemas rígidos exige pasos muy pequeños.

    Args:
        fxy: expresión en x e y.
        x0: abscisa inicial.
        y0: valor inicial.
        h: tamaño de paso distinto de cero.
        n: número de pasos (1-10000).

    Returns:
        JSON; resultado es un dict con x, y, y_final, tabla (n, x, y,
        k1..k4) y metricas (orden_global, lambda_estimado, h_lambda,
        limite_estabilidad, estable, error_estimado_y_final por Richardson).
        Falla si h es 0, la expresión es inválida, f no se puede evaluar o
        la solución diverge.
    """
    return _edo("Runge-Kutta 4", "rk4", fxy, x0, y0, h, n)


def adams_bashforth(fxy: str, x0: float, y0: float, h: float, n: int) -> str:
    """Resuelve y' = f(x, y), y(x0) = y0, con Adams-Bashforth de 2 pasos.

    Cuándo aplica: PVI no rígidos con paso constante; una sola evaluación
    de f por paso (reutiliza f_{n-1}). Fórmula:
    y_{n+1} = y_n + h·(3 f_n - f_{n-1})/2.
    Arranque: método multipaso, necesita y_1; se calcula con RK4
    (error local O(h⁵), global O(h⁴)), que no degrada el orden del esquema.
    Orden: error local O(h³), global O(h²) (Euler, de un paso, es O(h)).
    Estabilidad (explícito): para y' = λy con λ < 0, h|λ| < 1
    (intervalo de estabilidad real (-1, 0)), más estricto que Euler y RK4.

    Args:
        fxy: expresión en x e y.
        x0: abscisa inicial.
        y0: valor inicial.
        h: tamaño de paso constante distinto de cero.
        n: número total de pasos (1-10000), incluido el de arranque.

    Returns:
        JSON; resultado es un dict con x, y, y_final, tabla (n, x, y,
        f_n y f_{n-1}; el primer paso es RK4) y metricas (orden_global,
        lambda_estimado, h_lambda, limite_estabilidad, estable,
        error_estimado_y_final por Richardson).
        Falla si h es 0, la expresión es inválida, f no se puede evaluar o
        la solución diverge.
    """
    return _edo("Adams-Bashforth 2 pasos", "ab2", fxy, x0, y0, h, n)


adams_bashforth_2 = adams_bashforth   # alias de compatibilidad (no está en HERRAMIENTAS)


# ---------------------------------------------------------------- catálogo
def _ficha(categoria: str, nombre: str, parametros: dict, cuando: str,
           condiciones: list, fallos: list, orden: str, estabilidad: str) -> dict:
    return {"categoria": categoria, "nombre": nombre, "parametros": parametros,
            "cuando_aplica": cuando, "condiciones": condiciones, "modos_fallo": fallos,
            "orden_convergencia": orden, "estabilidad": estabilidad}


_FX = "str: expresión en x, p. ej. 'x^3 - x - 2'"
_FXY = "str: expresión en x e y, p. ej. 'x + y'"
_N_A = "No aplica (método directo, sin acumulación de iteraciones)."

CATALOGO_METODOS = {
    "error_absoluto_relativo": _ficha(
        "errores", "Error absoluto y relativo",
        {"valor_real": "float: valor exacto", "valor_aproximado": "float: aproximación"},
        "Medir la calidad de una aproximación cuando se conoce el valor exacto.",
        ["Valores finitos", "valor_real distinto de 0"],
        ["valor_real = 0 (error relativo indefinido)", "valores no finitos"],
        "No aplica.", _N_A),
    "redondeo_truncamiento": _ficha(
        "errores", "Redondeo y truncamiento",
        {"valor": "float", "cifras": "int: 0-15 decimales o 1-15 significativas",
         "tipo": "str: 'decimales' | 'significativas'"},
        "Comparar el error de redondear (mitad hacia arriba) frente a truncar.",
        ["Valor finito", "cifras en rango"],
        ["tipo inválido", "cifras fuera de rango"],
        "Redondeo: error ≤ 0.5·10^-d; truncamiento: error < 10^-d.", _N_A),
    "propagacion_errores": _ficha(
        "errores", "Propagación de errores (primer orden)",
        {"fxy": _FXY, "x": "float", "y": "float", "dx": "float >= 0", "dy": "float >= 0"},
        "Estimar la incertidumbre de z = f(x, y) a partir de las de x e y pequeñas.",
        ["f derivable y evaluable cerca de (x, y)", "dx, dy >= 0", "Errores pequeños"],
        ["Expresión inválida o fuera de dominio", "dx o dy negativos"],
        "Error de linealización O(dx², dy²).",
        "Cota máxima (suma de valores absolutos); no supone independencia."),
    "ieee754": _ficha(
        "errores", "Representación IEEE 754",
        {"valor": "float finito", "precision": "int: 32 | 64"},
        "Ver signo, exponente y mantisa de un real y su error de almacenamiento.",
        ["Valor finito", "precision 32 o 64", "En 32 bits, valor dentro del rango"],
        ["precision inválida", "desbordamiento en 32 bits"],
        "Épsilon de máquina: 2^-23 (32 bits) y 2^-52 (64 bits).", _N_A),
    "biseccion": _ficha(
        "raiz", "Bisección",
        {"fx": _FX, "a": "float", "b": "float: b > a", "tol": "float > 0",
         "max_iter": "int: 1-1000"},
        "Raíz de f continua con cambio de signo en [a, b]; robusto pero lento.",
        ["f continua en [a, b]", "f(a)·f(b) < 0", "a < b"],
        ["f(a) y f(b) con el mismo signo", "a >= b", "f no evaluable (dominio, división por 0)",
         "no converge en max_iter", "converge a una discontinuidad (no detectable)"],
        "Lineal (razón 1/2); n ≥ log2((b-a)/tol).",
        "Incondicionalmente estable (siempre converge si se cumplen las condiciones)."),
    "newton_raphson": _ficha(
        "raiz", "Newton-Raphson",
        {"fx": _FX, "x0": "float: estimación inicial", "dfx": "str: derivada (opcional)",
         "tol": "float > 0", "max_iter": "int: 1-1000"},
        "Raíz de f derivable con una buena estimación inicial; convergencia rápida.",
        ["f derivable", "f'(x) ≠ 0 en las iteraciones", "x0 cercano a la raíz"],
        ["Derivada nula o casi nula", "divergencia u oscilación", "no converge en max_iter",
         "f no evaluable"],
        "Cuadrática (p = 2) en raíces simples; lineal en raíces múltiples.",
        "Convergencia solo local: depende de x0."),
    "eliminacion_gaussiana": _ficha(
        "sistema_lineal", "Eliminación gaussiana con pivoteo parcial",
        {"A": "list[list[float]]: matriz n x n", "b": "list[float]: n términos"},
        "Sistema cuadrado con solución única; método directo O(n³).",
        ["A cuadrada (n ≤ 50), no singular", "len(b) = n"],
        ["Matriz singular o casi singular", "dimensiones inválidas",
         "mal condicionamiento (aviso si cond > 1e10)"],
        "No aplica (directo; error ∝ cond(A)·ε).",
        "Estable en la práctica con pivoteo parcial; precisión limitada por cond(A)."),
    "factorizacion_lu": _ficha(
        "sistema_lineal", "Factorización LU con pivoteo parcial (P A = L U)",
        {"A": "list[list[float]]: matriz n x n", "b": "list[float]: n términos"},
        "Resolver A x = b reutilizando la factorización; obtener L, U, P y det(A).",
        ["A cuadrada (n ≤ 50), no singular", "len(b) = n"],
        ["Matriz singular o casi singular", "dimensiones inválidas"],
        "No aplica (directo; error ∝ cond(A)·ε).",
        "Estable con pivoteo parcial; se reporta ||PA-LU||∞ y cond∞(A)."),
    "jacobi": _ficha(
        "sistema_lineal", "Jacobi",
        {"A": "list[list[float]]", "b": "list[float]", "x0": "list[float] | None",
         "tol": "float > 0", "max_iter": "int: 1-1000"},
        "Sistemas grandes o dispersos; actualización simultánea paralelizable.",
        ["Diagonal sin ceros", "Convergencia si ρ(T) < 1 (suficiente: diagonal dominante estricta)"],
        ["Cero en la diagonal", "divergencia (ρ ≥ 1)", "no converge en max_iter"],
        "Lineal con razón ρ(T); error ≈ ρ/(1-ρ)·||Δx||.",
        "Convergente para todo x0 si y solo si ρ(T) < 1."),
    "gauss_seidel": _ficha(
        "sistema_lineal", "Gauss-Seidel",
        {"A": "list[list[float]]", "b": "list[float]", "x0": "list[float] | None",
         "tol": "float > 0", "max_iter": "int: 1-1000"},
        "Igual que Jacobi pero usando valores ya actualizados; suele converger antes.",
        ["Diagonal sin ceros",
         "Convergencia si ρ(T) < 1 (suficiente: diagonal dominante estricta o A simétrica definida positiva)"],
        ["Cero en la diagonal", "divergencia (ρ ≥ 1)", "no converge en max_iter"],
        "Lineal con razón ρ(T) (normalmente menor que la de Jacobi).",
        "Convergente para todo x0 si y solo si ρ(T) < 1."),
    "lagrange": _ficha(
        "interpolacion", "Interpolación de Lagrange",
        {"x": "list[float]: abscisas distintas", "y": "list[float]", "xp": "float: punto"},
        "Evaluar el polinomio interpolante con pocos nodos.",
        ["Abscisas distintas", "2 a 200 puntos"],
        ["Abscisas repetidas", "listas de distinta longitud", "xp fuera del rango (extrapolación, aviso)"],
        "Error f^(n)(ξ)/n!·∏(xp - x_i).",
        "Con muchos nodos equiespaciados aparece el fenómeno de Runge."),
    "newton_diferencias_divididas": _ficha(
        "interpolacion", "Interpolación de Newton (diferencias divididas)",
        {"x": "list[float]: abscisas distintas", "y": "list[float]", "xp": "float: punto"},
        "Mismo polinomio que Lagrange; permite añadir nodos reutilizando coeficientes.",
        ["Abscisas distintas", "2 a 200 puntos"],
        ["Abscisas repetidas", "listas de distinta longitud", "xp fuera del rango (extrapolación, aviso)"],
        "Error f^(n)(ξ)/n!·∏(xp - x_i).",
        "Igual que Lagrange: sensible a Runge con nodos equiespaciados."),
    "minimos_cuadrados": _ficha(
        "interpolacion", "Mínimos cuadrados polinomial",
        {"x": "list[float]", "y": "list[float]", "grado": "int: 0-10"},
        "Ajustar datos ruidosos con un polinomio que no pasa por todos los puntos.",
        ["Al menos grado+1 abscisas distintas", "1 a 200 puntos"],
        ["Sistema singular (pocas abscisas distintas)", "grado fuera de rango",
         "Vandermonde mal condicionada (aviso cond > 1e8)"],
        "No aplica (ajuste); se reportan SSE, RMSE y R².",
        "Resuelto por SVD; el condicionamiento crece rápido con el grado."),
    "trapecio": _ficha(
        "integracion_derivacion", "Regla del trapecio (simple y compuesta)",
        {"fx": _FX, "a": "float", "b": "float: b > a", "n": "int: 1-10000"},
        "Integral definida de f continua; n=1 es la regla simple.",
        ["a < b", "f continua y evaluable en todos los nodos"],
        ["a >= b", "n inválido", "singularidad o dominio inválido en un nodo"],
        "Global O(h²): -(b-a)h²/12·f''(ξ); estimado por Richardson (n vs 2n).",
        "Estable para cualquier n; el error de redondeo crece muy poco."),
    "simpson": _ficha(
        "integracion_derivacion", "Simpson 1/3 y 3/8 (simple y compuesto)",
        {"fx": _FX, "a": "float", "b": "float: b > a",
         "n": "int: par (1/3) o múltiplo de 3 (3/8)", "regla": "str: '1/3' | '3/8'"},
        "Integral definida de f suave; exacta hasta grado 3.",
        ["a < b", "n par para 1/3; múltiplo de 3 para 3/8", "f suave y evaluable"],
        ["a >= b", "n con paridad o múltiplo incorrecto", "regla inválida",
         "singularidad o dominio inválido en un nodo"],
        "Global O(h⁴): -(b-a)h⁴/180·f⁗(ξ); estimado por Richardson (n vs 2n).",
        "Estable para cualquier n."),
    "diferencias_finitas": _ficha(
        "integracion_derivacion", "Diferenciación numérica (diferencias finitas)",
        {"fx": _FX, "x0": "float", "h": "float > 0",
         "esquema": "str: 'adelante' | 'atras' | 'central'", "orden": "int: 1 | 2"},
        "Aproximar f' o f'' en un punto de una función derivable.",
        ["h > 0 representable respecto a x0", "f definida en la plantilla"],
        ["h <= 0", "esquema u orden inválidos", "f no evaluable en la plantilla"],
        "Adelante/atrás O(h); central O(h²); Richardson para estimar el error.",
        "Compromiso truncamiento/redondeo: error de redondeo ≈ ε·|f|/h^orden."),
    "euler": _ficha(
        "pvi", "Euler explícito",
        {"fxy": _FXY, "x0": "float", "y0": "float", "h": "float ≠ 0", "n": "int: 1-10000"},
        "PVI y' = f(x, y), y(x0) = y0, no rígidos; aproximación básica.",
        ["f evaluable a lo largo de la solución", "h ≠ 0"],
        ["h = 0", "f no evaluable", "divergencia (valor no finito)",
         "paso inestable (aviso si h|λ| ≥ 2)"],
        "Local O(h²), global O(h).",
        "Explícito: h < 2/|λ| para y' = λy, λ < 0."),
    "rk4": _ficha(
        "pvi", "Runge-Kutta 4",
        {"fxy": _FXY, "x0": "float", "y0": "float", "h": "float ≠ 0", "n": "int: 1-10000"},
        "PVI no rígidos con buena precisión (4 evaluaciones de f por paso).",
        ["f suave y evaluable", "h ≠ 0"],
        ["h = 0", "f no evaluable", "divergencia (valor no finito)",
         "paso inestable (aviso si h|λ| ≥ 2.785)"],
        "Local O(h⁵), global O(h⁴).",
        "Explícito: h < 2.785/|λ| para y' = λy, λ < 0."),
    "adams_bashforth": _ficha(
        "pvi", "Adams-Bashforth 2 pasos",
        {"fxy": _FXY, "x0": "float", "y0": "float", "h": "float ≠ 0: constante",
         "n": "int: 1-10000"},
        "PVI no rígidos con paso constante; 1 evaluación de f por paso tras el arranque.",
        ["Paso constante", "y_1 se obtiene con RK4 (arranque)", "f suave y evaluable"],
        ["h = 0", "f no evaluable", "divergencia (valor no finito)",
         "paso inestable (aviso si h|λ| ≥ 1)"],
        "Local O(h³), global O(h²); el arranque RK4 (global O(h⁴)) no degrada el orden.",
        "Explícito: h < 1/|λ| para y' = λy, λ < 0 (más restrictivo que Euler y RK4)."),
}

for _nombre, _ficha_m in CATALOGO_METODOS.items():
    _ficha_m["firma"] = _nombre + str(inspect.signature(globals()[_nombre]))


HERRAMIENTAS = [
    error_absoluto_relativo, redondeo_truncamiento, propagacion_errores, ieee754,
    biseccion, newton_raphson, eliminacion_gaussiana, factorizacion_lu, jacobi,
    gauss_seidel, lagrange, newton_diferencias_divididas, minimos_cuadrados,
    trapecio, simpson, diferencias_finitas, euler, rk4, adams_bashforth,
]