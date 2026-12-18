"""
agregar_separadores.py — Añade líneas horizontales entre todas las filas de las tablas.
=======================================================================================

Recorre los .tex de la tesis y, dentro de cada entorno tabular/tabularx, entre la regla que
cierra el encabezado (primer \\midrule) y \\bottomrule:

* entre dos filas de un mismo grupo (la fila siguiente empieza con celdas vacías, como
  ocurre con \\multirow o con los bloques "Modelo / semana"), añade \\cmidrule(lr){k-n}
  desde la primera columna no vacía, para no cortar la celda agrupada;
* entre filas o grupos distintos, añade \\midrule (y reemplaza los \\addlinespace).

Es idempotente: si ya hay una regla entre dos filas, no añade otra. Se ejecuta después de
regenerar cualquier tabla con los scripts del repositorio:

    python agregar_separadores.py
"""
import glob
import re
import sys

REGLAS = ("\\midrule", "\\cmidrule", "\\hline", "\\toprule", "\\bottomrule")
BEGIN = re.compile(r"\\begin\{(tabularx?|longtable)\}")


def es_regla(linea):
    s = linea.strip()
    return s.startswith(REGLAS) or s.startswith("\\addlinespace")


def celdas_vacias_iniciales(fila):
    """Número de celdas vacías al inicio de la fila (separadas por & no escapados)."""
    partes = re.split(r"(?<!\\)&", fila)
    k = 0
    for p in partes[:-1]:
        if p.strip() == "":
            k += 1
        else:
            break
    return k


def n_columnas(filas):
    return max(len(re.split(r"(?<!\\)&", f)) for f in filas) if filas else 1


def procesar_cuerpo(lineas):
    """lineas: líneas entre el primer \\midrule y \\bottomrule (sin incluirlos)."""
    # 1) agrupar en elementos: ('fila', texto) o ('regla', texto) o ('otro', texto)
    elems, buf = [], []
    for ln in lineas:
        s = ln.strip()
        if not buf and (es_regla(ln) or s == "" or s.startswith("%")):
            elems.append(("regla" if es_regla(ln) else "otro", ln))
            continue
        buf.append(ln)
        if re.search(r"\\\\(\[[^\]]*\])?\s*(%.*)?$", s):
            elems.append(("fila", "\n".join(buf)))
            buf = []
    if buf:                                   # fila sin \\ final (no debería ocurrir)
        elems.append(("otro", "\n".join(buf)))
    filas = [t for k, t in elems if k == "fila"]
    n = n_columnas(filas)
    # 2) reconstruir con separadores
    out = []
    for i, (k, t) in enumerate(elems):
        if k == "regla" and t.strip().startswith("\\addlinespace"):
            continue                          # se sustituye por \midrule más abajo
        out.append(t)
        if k != "fila":
            continue
        # siguiente elemento significativo
        j = i + 1
        hay_regla = False
        while j < len(elems) and elems[j][0] != "fila":
            if elems[j][0] == "regla" and not elems[j][1].strip().startswith("\\addlinespace"):
                hay_regla = True
            j += 1
        if j >= len(elems) or hay_regla:
            continue                          # última fila o ya separada
        siguiente = elems[j][1]
        vacias = celdas_vacias_iniciales(siguiente)
        habia_espacio = any(elems[m][1].strip().startswith("\\addlinespace") for m in range(i + 1, j))
        if vacias > 0 and not habia_espacio and vacias < n:
            out.append(f"\\cmidrule(lr){{{vacias + 1}-{n}}}")
        else:
            out.append("\\midrule")
    return out


def procesar_texto(txt):
    lineas = txt.split("\n")
    res, i, cambios = [], 0, 0
    while i < len(lineas):
        ln = lineas[i]
        res.append(ln)
        if BEGIN.search(ln):
            # buscar el final del entorno
            j = i + 1
            while j < len(lineas) and not re.search(r"\\end\{(tabularx?|longtable)\}", lineas[j]):
                j += 1
            bloque = lineas[i + 1:j]
            try:
                a = next(k for k, l in enumerate(bloque) if l.strip().startswith("\\midrule"))
                b = max(k for k, l in enumerate(bloque) if l.strip().startswith("\\bottomrule"))
            except (StopIteration, ValueError):
                res.extend(bloque)
                i = j
                continue
            nuevo = bloque[:a + 1] + procesar_cuerpo(bloque[a + 1:b]) + bloque[b:]
            cambios += int(nuevo != bloque)
            res.extend(nuevo)
            i = j
            continue
        i += 1
    return "\n".join(res), cambios


def main():
    archivos = sys.argv[1:] or sorted(glob.glob("*.tex") + glob.glob("tablas/*.tex"))
    total = 0
    for f in archivos:
        txt = open(f, encoding="utf-8").read()
        nuevo, c = procesar_texto(txt)
        if nuevo != txt:
            open(f, "w", encoding="utf-8").write(nuevo)
            total += c
            print(f"{f}: {c} tabla(s) modificada(s)")
    print("Tablas modificadas:", total)


if __name__ == "__main__":
    main()
