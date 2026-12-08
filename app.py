import json
import os
import re
import gradio as gr
from google import genai
from google.genai import types

import metodos_numericos as mn

CATEGORIAS_VALIDAS = {
    "pvi",
    "raiz",
    "integral",
    "derivada",
    "sistema_lineal",
    "interpolacion",
    "errores",
}


def _obtener_herramientas() -> list:
    if hasattr(mn, "HERRAMIENTAS") and isinstance(mn.HERRAMIENTAS, (list, tuple)) and mn.HERRAMIENTAS:
        return list(mn.HERRAMIENTAS)

    nombres_esperados = [
        "error_absoluto_relativo",
        "redondeo_truncamiento",
        "propagacion_errores",
        "ieee754",
        "biseccion",
        "newton_raphson",
        "eliminacion_gaussiana",
        "factorizacion_lu",
        "jacobi",
        "gauss_seidel",
        "lagrange",
        "newton_diferencias_divididas",
        "minimos_cuadrados",
        "trapecio",
        "simpson",
        "diferencias_finitas",
        "euler",
        "rk4",
        "adams_bashforth",
    ]
    return [getattr(mn, nombre) for nombre in nombres_esperados if hasattr(mn, nombre)]


HERRAMIENTAS_DISPONIBLES = _obtener_herramientas()
FUNCIONES_POR_NOMBRE = {
    getattr(fn, "__name__", ""): fn for fn in HERRAMIENTAS_DISPONIBLES if callable(fn)
}


def _formatear_catalogo() -> str:
    catalogo = getattr(mn, "CATALOGO_METODOS", None)
    if isinstance(catalogo, dict) and catalogo:
        return json.dumps(catalogo, ensure_ascii=False, indent=2)
    if isinstance(catalogo, list) and catalogo:
        return json.dumps(catalogo, ensure_ascii=False, indent=2)

    # Respaldo automático desde las funciones y docstrings si CATALOGO_METODOS no existe
    resumen_fns = []
    for fn in HERRAMIENTAS_DISPONIBLES:
        resumen_fns.append(
            {
                "funcion": getattr(fn, "__name__", ""),
                "docstring": (getattr(fn, "__doc__", "") or "").strip(),
            }
        )
    return json.dumps(resumen_fns, ensure_ascii=False, indent=2)


def _extraer_dict_metodo(obj) -> dict | None:
    if isinstance(obj, dict):
        if "metodo" in obj and "procedimiento" in obj:
            return obj
        for valor in obj.values():
            encontrado = _extraer_dict_metodo(valor)
            if encontrado:
                return encontrado
    elif isinstance(obj, list):
        for item in obj:
            encontrado = _extraer_dict_metodo(item)
            if encontrado:
                return encontrado
    elif isinstance(obj, str):
        texto = obj.strip()
        if texto.startswith("{") and texto.endswith("}"):
            try:
                parsed = json.loads(texto)
                return _extraer_dict_metodo(parsed)
            except Exception:
                return None
    return None


def _construir_config(system_instruction: str) -> types.GenerateContentConfig:
    thinking_cfg = None
    if hasattr(types, "ThinkingConfig"):
        try:
            thinking_cfg = types.ThinkingConfig(include_thoughts=True)
        except Exception:
            thinking_cfg = None

    config_kwargs = {
        "system_instruction": system_instruction,
        "tools": HERRAMIENTAS_DISPONIBLES,
        "temperature": 0,
    }
    if thinking_cfg is not None:
        config_kwargs["thinking_config"] = thinking_cfg

    return types.GenerateContentConfig(**config_kwargs)


def _extraer_pensamientos_y_traza(
    chat, response
) -> tuple[list[str], list[str], list[tuple[str, dict, dict]]]:
    pensamientos: list[str] = []
    vistos_pensamiento: set[str] = set()
    traza_debug: list[str] = []
    vistos_traza: set[str] = set()
    ejecuciones: list[tuple[str, dict, dict]] = []

    fuentes = list(chat.get_history())
    for cand in getattr(response, "candidates", None) or []:
        contenido = getattr(cand, "content", None)
        if contenido is not None:
            fuentes.append(contenido)

    ultimo_nombre_fn = ""
    ultimos_args_fn: dict = {}

    for mensaje in fuentes:
        rol = getattr(mensaje, "role", "desconocido")
        for parte in getattr(mensaje, "parts", []) or []:
            texto_parte = getattr(parte, "text", None)
            es_pensamiento = bool(getattr(parte, "thought", False))

            if es_pensamiento and texto_parte:
                limpio = texto_parte.strip()
                clave_p = f"{rol}:{limpio}"
                if clave_p not in vistos_pensamiento:
                    vistos_pensamiento.add(clave_p)
                    pensamientos.append(limpio)

            fn_call = getattr(parte, "function_call", None)
            if fn_call:
                nombre_fn = getattr(fn_call, "name", "") or ""
                args_dict = dict(getattr(fn_call, "args", None) or {})
                ultimo_nombre_fn = nombre_fn
                ultimos_args_fn = args_dict
                linea_call = (
                    f"- **Función invocada ({rol}):** "
                    f"`{nombre_fn}({json.dumps(args_dict, ensure_ascii=False)})`"
                )
                if linea_call not in vistos_traza:
                    vistos_traza.add(linea_call)
                    traza_debug.append(linea_call)

            fn_resp = getattr(parte, "function_response", None)
            if fn_resp and getattr(fn_resp, "response", None):
                resp_name = getattr(fn_resp, "name", "") or ultimo_nombre_fn
                linea_resp = f"- **Respuesta de herramienta:** `{resp_name}`"
                if linea_resp not in vistos_traza:
                    vistos_traza.add(linea_resp)
                    traza_debug.append(linea_resp)
                posible = _extraer_dict_metodo(fn_resp.response)
                if posible:
                    ejecuciones.append((resp_name, dict(ultimos_args_fn), posible))

    return pensamientos, traza_debug, ejecuciones


def _extraer_numero_principal(resultado) -> float | None:
    if isinstance(resultado, (int, float)) and not isinstance(resultado, bool):
        return float(resultado)
    if isinstance(resultado, dict):
        for clave in ("valor", "x", "resultado", "y_final"):
            val = resultado.get(clave)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
        vec = resultado.get("x")
        if isinstance(vec, list) and vec and isinstance(vec[-1], (int, float)):
            return float(vec[-1])
    if isinstance(resultado, list) and resultado and isinstance(resultado[-1], (int, float)):
        return float(resultado[-1])
    return None


def _estimar_estabilidad_pvi(fxy: str, x0: float, y0: float, h: float) -> str | None:
    """Estima df/dy cerca de (x0, y0) usando _compilar de metodos_numericos y evalúa h < 2/|lambda|."""
    if not hasattr(mn, "_compilar"):
        return None
    try:
        f = mn._compilar(fxy, ("x", "y"))
        eps_y = 1e-6 * max(1.0, abs(float(y0)))
        lam = (f(float(x0), float(y0) + eps_y) - f(float(x0), float(y0) - eps_y)) / (2.0 * eps_y)
        abs_lam = abs(float(lam))
        if abs_lam < 1e-14:
            return f"Estabilidad PVI: ∂f/∂y ≈ {lam:.6g} (casi nula; no se detecta rigidez local inmediata)."
        cota_h = 2.0 / abs_lam
        estado = "ESTABLE (cumple h < 2/|λ|)" if abs(float(h)) < cota_h else "POSIBLE INESTABILIDAD (no cumple h < 2/|λ|)"
        return (
            f"Estabilidad PVI (esquema explícito): ∂f/∂y ≈ {lam:.6g}, |λ| ≈ {abs_lam:.6g}, "
            f"cota h < {cota_h:.6g}, |h| = {abs(float(h)):.6g} -> **{estado}**."
        )
    except Exception as exc:
        return f"Estabilidad PVI: no se pudo estimar automáticamente ({exc})."


def _verificar_ejecucion(fn_name: str, args_usados: dict, datos_metodo: dict, enunciado: str) -> list[str]:
    """Verifica contra solución exacta si se menciona en el enunciado, con h/2 o 2*n, y revisa estabilidad."""
    notas: list[str] = []
    if not datos_metodo.get("exito", False):
        return [f"Ejecución sin éxito: {datos_metodo.get('error', 'error no especificado')}."]

    res_orig = datos_metodo.get("resultado")
    num_orig = _extraer_numero_principal(res_orig)

    # 1. Comparación contra solución exacta si el usuario menciona explícitamente un valor exacto/analítico
    match_exacta = re.search(
        r"(?:soluci[oó]n\s+exacta|valor\s+exacto|exacta?)\s*(?:es|=|:)?\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)",
        enunciado,
        flags=re.IGNORECASE,
    )
    if match_exacta and num_orig is not None:
        val_exacto = float(match_exacta.group(1))
        err_abs = abs(num_orig - val_exacto)
        err_rel = (err_abs / abs(val_exacto)) if val_exacto != 0 else None
        extra_rel = f", error relativo = {err_rel:.6g}" if err_rel is not None else ""
        notas.append(
            f"Verificación contra exacta ({val_exacto:.10g}): error absoluto = {err_abs:.6g}{extra_rel}."
        )

    # 2. Refinamiento con h/2 (si hay parámetro h) o duplicando n (si hay parámetro n en métodos de paso/subintervalos)
    fn = FUNCIONES_POR_NOMBRE.get(fn_name)
    if callable(fn) and num_orig is not None and isinstance(args_usados, dict):
        args_ref = dict(args_usados)
        refinado = False
        etiqueta_ref = ""

        if "h" in args_ref and isinstance(args_ref["h"], (int, float)) and args_ref["h"] != 0:
            h_nuevo = float(args_ref["h"]) / 2.0
            args_ref["h"] = h_nuevo
            etiqueta_ref = f"h/2 ({h_nuevo:.6g})"
            if "n" in args_ref and isinstance(args_ref["n"], (int, float)):
                args_ref["n"] = int(args_ref["n"]) * 2
            refinado = True
        elif fn_name in ("trapecio", "simpson") and "n" in args_ref and isinstance(args_ref["n"], (int, float)):
            n_nuevo = int(args_ref["n"]) * 2
            args_ref["n"] = n_nuevo
            etiqueta_ref = f"2*n ({n_nuevo} subintervalos)"
            refinado = True

        if refinado:
            try:
                raw_ref = fn(**args_ref)
                datos_ref = _extraer_dict_metodo(raw_ref)
                if datos_ref and datos_ref.get("exito"):
                    num_ref = _extraer_numero_principal(datos_ref.get("resultado"))
                    if num_ref is not None:
                        diff_ref = abs(num_ref - num_orig)
                        notas.append(
                            f"Verificación por refinamiento con {etiqueta_ref}: valor refinado = {num_ref:.10g}, "
                            f"|diferencia| = {diff_ref:.6g}."
                        )
            except Exception as exc:
                notas.append(f"Verificación por refinamiento: no pudo ejecutarse ({exc}).")

    # 3. Estabilidad para PVI / EDOs
    if fn_name in ("euler", "rk4", "adams_bashforth") and isinstance(args_usados, dict):
        if all(k in args_usados for k in ("fxy", "x0", "y0", "h")):
            nota_est = _estimar_estabilidad_pvi(
                str(args_usados["fxy"]),
                float(args_usados["x0"]),
                float(args_usados["y0"]),
                float(args_usados["h"]),
            )
            if nota_est:
                notas.append(nota_est)

    if not notas:
        notas.append("Verificación numérica aplicada sobre la ejecución en Python (sin refinamiento de paso adicional).")

    return notas


def _construir_tabla_pasos(pasos: list) -> str:
    if not pasos:
        return "_Sin pasos tabulados._"

    filas = []
    for idx, paso in enumerate(pasos, start=1):
        texto = str(paso)
        # Intenta separar etiqueta (ej. "Iter 1:" o "i=0:") del detalle
        if ":" in texto:
            etiqueta, detalle = texto.split(":", 1)
            filas.append(f"| {idx} | {etiqueta.strip()} | {detalle.strip()} |")
        else:
            filas.append(f"| {idx} | Paso {idx} | {texto.strip()} |")

    encabezado = "| # | Etapa / Iteración | Detalle |\n| :---: | :--- | :--- |"
    return encabezado + "\n" + "\n".join(filas)


def resolver_problema(api_key: str, enunciado: str):
    clave = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not clave:
        return "Falta API Key", "Ingresa tu API Key de Google AI Studio.", ""
    if not enunciado.strip():
        return "Sin problema", "Escribe un enunciado de métodos numéricos.", ""

    client = genai.Client(api_key=clave)

    catalogo_texto = _formatear_catalogo()
    system_instruction = (
        "Eres un asistente riguroso de métodos numéricos. Sigue este flujo:\n"
        "1. Clasifica el problema en una de estas categorías: pvi, raiz, integral, derivada, "
        "sistema_lineal, interpolacion, errores.\n"
        "2. Si el problema es de optimización o de cualquier tema/condición que NO encaje en el registro "
        "de métodos disponibles, NO inventes ningún método ni calcules a mano: indícalo claramente y explica por qué no aplica.\n"
        "3. Si encaja, consulta el registro de métodos (firma, cuándo aplica, condiciones, modos de fallo, "
        "orden de convergencia y estabilidad como h < 2/|λ| cuando aplique), extrae los parámetros del enunciado "
        "y llama a la herramienta correspondiente en Python. Nunca hagas el cálculo numérico tú mismo.\n\n"
        f"REGISTRO DE MÉTODOS:\n{catalogo_texto}"
    )

    config = _construir_config(system_instruction)
    chat = client.chats.create(
        model="gemini-3.5-flash-lite",
        config=config,
    )

    try:
        response = chat.send_message(enunciado)
    except Exception as e:
        return (
            "Servicio ocupado / Error",
            f"No se pudo completar la consulta con Gemini ahora mismo: {e}",
            "",
        )

    pensamientos, traza_debug, ejecuciones = _extraer_pensamientos_y_traza(chat, response)
    traza_texto = "\n".join(traza_debug) if traza_debug else "_Sin llamadas a herramientas registradas._"
    pensamiento_texto = (
        "\n\n".join(pensamientos)
        if pensamientos
        else "_No se recibieron bloques de pensamiento visibles en esta respuesta; revisa la **Traza** para ver la clasificación, función invocada y argumentos._"
    )

    if ejecuciones:
        fn_name, args_usados, datos_metodo = ejecuciones[-1]
        metodo_usado = datos_metodo.get("metodo", fn_name or "Método detectado")
        pasos = datos_metodo.get("procedimiento", [])
        pasos_lista = pasos if isinstance(pasos, list) else [str(pasos)]
        proc_texto = "\n".join(pasos_lista)
        tabla_md = _construir_tabla_pasos(pasos_lista)

        if not datos_metodo.get("exito", False):
            error_msg = datos_metodo.get("error", "Error desconocido")
            resumen = (
                f"**Método seleccionado:** {metodo_usado}\n\n"
                f"**Estado:** Error\n\n"
                f"**Error reportado:** `{error_msg}`\n\n"
                f"**Argumentos extraídos:** `{json.dumps(args_usados or {}, ensure_ascii=False)}`\n\n"
                f"**Tabla de pasos:**\n{tabla_md}\n\n"
                f"**Proceso de pensamiento:**\n{pensamiento_texto}\n\n"
                f"**Traza:**\n{traza_texto}"
            )
            return metodo_usado, resumen, proc_texto

        verificaciones = _verificar_ejecucion(fn_name, args_usados, datos_metodo, enunciado)
        verif_md = "\n".join(f"- {v}" for v in verificaciones)

        resumen = (
            f"**Método seleccionado:** {metodo_usado}\n\n"
            f"**Argumentos extraídos:** `{json.dumps(args_usados or {}, ensure_ascii=False)}`\n\n"
            f"**Resultado:** `{json.dumps(datos_metodo.get('resultado'), ensure_ascii=False)}`\n\n"
            f"**Verificación y error:**\n{verif_md}\n\n"
            f"**Tabla de pasos:**\n{tabla_md}\n\n"
            f"**Explicación del modelo:** {response.text or ''}\n\n"
            f"**Proceso de pensamiento:**\n{pensamiento_texto}\n\n"
            f"**Traza:**\n{traza_texto}"
        )
        return metodo_usado, resumen, proc_texto

    # Si no se invocó ninguna herramienta, no inventamos solución numérica
    texto_modelo = response.text or (
        "El problema no encaja en los métodos numéricos disponibles o faltan datos necesarios para ejecutarlo."
    )
    resumen = (
        f"{texto_modelo}\n\n"
        f"**Proceso de pensamiento:**\n{pensamiento_texto}\n\n"
        f"**Traza:**\n{traza_texto}"
    )
    return "Sin método aplicable / No invocado", resumen, ""


with gr.Blocks(title="Prototipo Métodos Numéricos + IA") as demo:
    gr.Markdown("# Prototipo: Métodos Numéricos + IA")
    api_input = gr.Textbox(
        label="Gemini API Key (gratis en Google AI Studio)",
        type="password",
        placeholder="Pega aquí tu API key o usa GEMINI_API_KEY en el entorno",
    )
    problema_input = gr.Textbox(
        label="Enunciado del problema",
        lines=3,
        placeholder="Ej.: Resuelve dy/dx = -2*x*y con y(0) = 1, h = 0.1 y n = 4 pasos por RK4",
    )
    btn = gr.Button("Resolver")

    metodo_out = gr.Textbox(label="Método usado")
    resumen_out = gr.Markdown(label="Resultado, verificación, tabla y traza")
    proc_out = gr.Textbox(label="Procedimiento (generado por tu algoritmo)", lines=12)

    btn.click(
        fn=resolver_problema,
        inputs=[api_input, problema_input],
        outputs=[metodo_out, resumen_out, proc_out],
    )

if __name__ == "__main__":
    demo.launch()