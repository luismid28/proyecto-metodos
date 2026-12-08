import math
import numpy as np


def _eval_expr(expr: str, x: float) -> float:
    permitidos = {
        "x": x,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "exp": math.exp,
        "log": math.log,
        "sqrt": math.sqrt,
        "abs": abs,
        "pi": math.pi,
        "e": math.e,
    }
    return float(eval(expr, {"__builtins__": {}}, permitidos))


def biseccion(expr: str, a: float, b: float, tol: float = 1e-5, max_iter: int = 50) -> dict:
    fa = _eval_expr(expr, a)
    fb = _eval_expr(expr, b)

    if fa * fb > 0:
        return {
            "metodo": "Bisección",
            "exito": False,
            "error": f"No hay cambio de signo en [{a}, {b}]: f({a})={fa}, f({b})={fb}.",
            "procedimiento": [],
        }

    pasos = []
    c = a
    for i in range(1, max_iter + 1):
        c = (a + b) / 2.0
        fc = _eval_expr(expr, c)
        error_est = abs(b - a) / 2.0

        pasos.append(
            f"Iter {i}: a={a:.6f}, b={b:.6f}, c={c:.6f}, f(c)={fc:.6e}, error≈{error_est:.6e}"
        )

        if abs(fc) < tol or error_est < tol:
            return {
                "metodo": "Bisección",
                "exito": True,
                "resultado": c,
                "iteraciones": i,
                "procedimiento": pasos,
            }

        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc

    return {
        "metodo": "Bisección",
        "exito": True,
        "resultado": c,
        "iteraciones": max_iter,
        "procedimiento": pasos,
    }


def newton_raphson(expr: str, df_expr: str, x0: float, tol: float = 1e-6, max_iter: int = 30) -> dict:
    pasos = []
    x = float(x0)

    for i in range(1, max_iter + 1):
        fx = _eval_expr(expr, x)
        dfx = _eval_expr(df_expr, x)

        if abs(dfx) < 1e-12:
            return {
                "metodo": "Newton-Raphson",
                "exito": False,
                "error": f"Derivada cercana a cero en x={x:.6f}.",
                "procedimiento": pasos,
            }

        x_next = x - fx / dfx
        error_est = abs(x_next - x)
        pasos.append(
            f"Iter {i}: x={x:.6f}, f(x)={fx:.6e}, f'(x)={dfx:.6e}, x_sig={x_next:.6f}, |dx|={error_est:.6e}"
        )

        x = x_next
        if error_est < tol or abs(_eval_expr(expr, x)) < tol:
            return {
                "metodo": "Newton-Raphson",
                "exito": True,
                "resultado": x,
                "iteraciones": i,
                "procedimiento": pasos,
            }

    return {
        "metodo": "Newton-Raphson",
        "exito": True,
        "resultado": x,
        "iteraciones": max_iter,
        "procedimiento": pasos,
    }


def eliminacion_gaussiana(A: list[list[float]], b: list[float]) -> dict:
    M = np.array(A, dtype=float)
    rhs = np.array(b, dtype=float)
    n = len(rhs)

    if M.shape != (n, n):
        return {
            "metodo": "Eliminación Gaussiana",
            "exito": False,
            "error": "La matriz A debe ser cuadrada y coincidir con el tamaño de b.",
            "procedimiento": [],
        }

    aug = np.column_stack([M, rhs])
    pasos = [f"Matriz aumentada inicial:\n{np.round(aug, 4)}"]

    for col in range(n):
        pivote_rel = int(np.argmax(np.abs(aug[col:, col]))) + col
        if abs(aug[pivote_rel, col]) < 1e-12:
            return {
                "metodo": "Eliminación Gaussiana",
                "exito": False,
                "error": "Matriz singular o sin pivote no nulo.",
                "procedimiento": pasos,
            }

        if pivote_rel != col:
            aug[[col, pivote_rel]] = aug[[pivote_rel, col]]
            pasos.append(f"Intercambio fila {col + 1} <-> fila {pivote_rel + 1}:\n{np.round(aug, 4)}")

        for fila in range(col + 1, n):
            factor = aug[fila, col] / aug[col, col]
            aug[fila, col:] = aug[fila, col:] - factor * aug[col, col:]
            pasos.append(
                f"F{fila + 1} = F{fila + 1} - ({factor:.4f})*F{col + 1}:\n{np.round(aug, 4)}"
            )

    x = np.zeros(n)
    for fila in range(n - 1, -1, -1):
        suma = np.dot(aug[fila, fila + 1 : n], x[fila + 1 : n])
        x[fila] = (aug[fila, n] - suma) / aug[fila, fila]

    pasos.append(f"Sustitución hacia atrás -> x = {np.round(x, 6).tolist()}")

    return {
        "metodo": "Eliminación Gaussiana",
        "exito": True,
        "resultado": x.tolist(),
        "procedimiento": pasos,
    }