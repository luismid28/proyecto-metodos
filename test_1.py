import json
import metodos_numericos as mn

salida = mn.biseccion(fx="x**3 - x - 2", a=1.0, b=2.0, tol=1e-5, max_iter=100)
datos = json.loads(salida)

print("Método:", datos.get("metodo"))
print("Éxito:", datos.get("exito"))
print("Error:", datos.get("error"))
print("Resultado:", datos.get("resultado"))
print("Pasos:", len(datos.get("procedimiento", [])))

for paso in datos.get("procedimiento", []):
    print("  ", paso)