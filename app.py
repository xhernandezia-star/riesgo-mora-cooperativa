# Plantilla de la aplicación · Análisis de Datos Socioeconómicos y Empresariales II, UTPL
#
# Publica una red neuronal ya entrenada como una página web que cualquiera abre en el navegador.
# La aplicación no usa TensorFlow ni Keras: lee modelo.npz, que guarda los números del modelo y
# los de la preparación de los datos, y hace la predicción con NumPy, capa por capa.
#
# Necesita tres archivos juntos, en la misma carpeta: este app.py, modelo.npz y requirements.txt.
# Lo único que se adapta a cada caso es la PARTE 1. Las partes 2, 3 y 4 no se tocan.

import json                      # para leer la ficha del modelo, que viene escrita como texto
from pathlib import Path         # para armar la ruta de modelo.npz en cualquier computador

import numpy as np               # las cuentas del modelo: multiplicar matrices y sumar
import streamlit as st           # la página web: cada st.algo dibuja un elemento en pantalla


# ================================================================================================
# PARTE 1 · Lo que se adapta a cada caso
# ================================================================================================

# El título de la página, la frase que explica qué hace y el nombre del resultado.
TITULO = "Riesgo de mora a 90 días"
DESCRIPCION = ("Escribe los datos del socio y del crédito, y pulsa Calcular. La aplicación estima "
               "la probabilidad de que el socio caiga en mora de más de 90 días.")
RESULTADO = "Probabilidad de mora a 90 días"

# El aviso que se ve antes del formulario: de dónde salen los datos y para qué no sirve el modelo.
AVISO = ("Modelo de práctica, entrenado con datos sintéticos de una cooperativa que no existe. "
         "No sirve para decidir sobre personas reales.")

# El nombre con que cada variable aparece en el formulario. La que no está en esta lista aparece
# con su nombre de columna, cambiando los guiones bajos por espacios.
ETIQUETAS = {
    "edad": "Edad (años)",
    "antiguedad_socio_meses": "Antigüedad como socio (meses)",
    "ingreso_mensual": "Ingreso mensual (USD)",
    "saldo_ahorros": "Saldo de ahorros (USD)",
    "num_creditos_previos": "Créditos anteriores",
    "monto_credito": "Monto del crédito (USD)",
    "plazo_meses": "Plazo (meses)",
    "tasa_interes_anual": "Tasa de interés anual (%)",
    "dias_mora_max_12m": "Días de mora máximos en 12 meses",
    "num_refinanciamientos": "Refinanciamientos",
    "destino_credito": "Destino del crédito",
    "sector_laboral": "Sector laboral",
    "zona": "Zona",
    "garantia": "Garantía",
}

# Las variables que la aplicación calcula sola, en vez de pedirlas. Aquí son dos: la cuota sale
# del monto, el plazo y la tasa, y la carga financiera es la parte del ingreso que se lleva la
# cuota. Si en tu caso no hay ninguna, deja la lista vacía, CALCULADAS = [], y deja en la función
# calcular solo su última línea, return valores, que devuelve todo sin cambios.
CALCULADAS = ["cuota_mensual", "carga_financiera"]


def calcular(valores):
    # valores es un diccionario: el nombre de cada variable y lo que se escribió en el formulario.
    # La cuota, con la fórmula del sistema francés que usan los bancos; i es la tasa mensual.
    i = valores["tasa_interes_anual"] / 100 / 12
    cuota = valores["monto_credito"] * i / (1 - (1 + i) ** (-valores["plazo_meses"]))
    valores["cuota_mensual"] = round(cuota, 2)
    # La carga, entre 0,02 y 0,95 y con cuatro decimales, como en el conjunto de datos.
    carga = valores["cuota_mensual"] / valores["ingreso_mensual"]
    valores["carga_financiera"] = round(min(max(carga, 0.02), 0.95), 4)
    return valores


# ================================================================================================
# PARTE 2 · Leer el modelo
# ================================================================================================

# La carpeta donde está este archivo; modelo.npz tiene que estar en la misma.
AQUI = Path(__file__).resolve().parent
# np.load abre el archivo. Dentro van las matrices de pesos (W0, W1...), los vectores de sesgos
# (b0, b1...), las medianas, la media y la escala, y una ficha escrita como texto.
modelo = np.load(AQUI / "modelo.npz")
# La ficha guarda lo que no son números: el nombre de cada variable, su rango en el
# entrenamiento, las categorías, la función de activación de cada capa y el registro de ejemplo.
ficha = json.loads(str(modelo["ficha"]))


# ================================================================================================
# PARTE 3 · La predicción, con NumPy (la misma función del cuaderno)
# ================================================================================================

def predecir(modelo, ficha, datos):
    """Repite la preparación del cuaderno y después las capas de la red neuronal, en orden."""
    # 1. Las variables numéricas, en el orden en que las vio la red, como una tabla de números.
    #    np.column_stack pone una variable al lado de otra; float64 son números con decimales.
    numeros = np.column_stack([np.asarray(datos[v], dtype="float64") for v in ficha["numericas"]])
    # 2. Imputar: donde falta un valor (nan) va la mediana que se aprendió del entrenamiento.
    numeros = np.where(np.isnan(numeros), modelo["medianas"], numeros)
    # 3. Estandarizar: a cada variable se le resta su media y se la divide por su escala.
    numeros = (numeros - modelo["media"]) / modelo["escala"]
    # 4. One-Hot Encoding: cada categoría se vuelve una columna de ceros y unos. Una categoría
    #    que el entrenamiento no vio queda con todo en cero, como hace OneHotEncoder con ignore.
    columnas = [numeros]
    for v, categorias in zip(ficha["categoricas"], ficha["categorias"]):
        texto = np.asarray(datos[v]).astype(str)
        columnas.append((texto[:, None] == np.array(categorias)[None, :]).astype("float64"))
    h = np.hstack(columnas)            # la misma tabla de entrada que recibió la red en Keras
    # 5. Las capas: en cada una, h por la matriz de pesos, más el sesgo, y la función de activación.
    for j, activacion in enumerate(ficha["activaciones"]):
        h = h @ modelo[f"W{j}"] + modelo[f"b{j}"]       # el signo @ multiplica matrices
        if activacion == "relu":
            h = np.maximum(h, 0.0)                         # deja lo positivo y corta lo negativo
        elif activacion == "sigmoid":
            h = 1.0 / (1.0 + np.exp(-np.clip(h, -60, 60)))  # comprime entre 0 y 1
        elif activacion == "tanh":
            h = np.tanh(h)                                 # comprime entre -1 y 1
        elif activacion == "softmax":
            e = np.exp(h - h.max(axis=1, keepdims=True))   # probabilidades que suman uno
            h = e / e.sum(axis=1, keepdims=True)
        elif activacion != "linear":                       # linear deja el número como está
            raise ValueError(f"Función de activación no prevista: {activacion}")
    # 6. Si la variable objetivo se estandarizó para entrenar, vuelve a sus unidades.
    if "media_y" in ficha:
        h = h * ficha["escala_y"] + ficha["media_y"]
    return h


# ================================================================================================
# PARTE 4 · La página
# ================================================================================================

st.set_page_config(page_title=TITULO, layout="centered")   # el nombre de la pestaña del navegador
st.title(TITULO)
st.write(DESCRIPCION)
st.info(AVISO)                                             # un recuadro azul con el aviso


def etiqueta(v):
    # El nombre que se ve en el formulario: el de ETIQUETAS o, si no está, el de la columna.
    return ETIQUETAS.get(v, v.replace("_", " ").capitalize())


def numero(x, decimales=2):
    # Escribe un número con coma decimal, como se escribe en Ecuador: 4678,26.
    return f"{x:.{decimales}f}".replace(".", ",")


# st.form agrupa los campos y no calcula nada hasta que se pulsa el botón.
with st.form("datos"):
    datos = {}
    pedir = [v for v in ficha["numericas"] if v not in CALCULADAS] + ficha["categoricas"]
    mitad = (len(pedir) + 1) // 2                          # la primera mitad va a la izquierda
    izquierda, derecha = st.columns(2)                     # el formulario en dos columnas
    for k, v in enumerate(pedir):
        lado = izquierda if k < mitad else derecha
        inicio = ficha["ejemplo"][v]                       # el valor con que arranca el campo
        if v in ficha["categoricas"]:
            # Las variables de texto se eligen de una lista con las categorías del entrenamiento.
            opciones = ficha["categorias"][ficha["categoricas"].index(v)]
            datos[v] = lado.selectbox(etiqueta(v), opciones, index=opciones.index(str(inicio)))
            continue
        n = ficha["numericas"].index(v)                    # la posición de la variable en la ficha
        # Solo se admiten valores dentro del rango que vio la red al entrenar: fuera de ese rango
        # la red extrapola, y su respuesta no se apoya en ningún dato.
        minimo, maximo = ficha["minimos"][n], ficha["maximos"][n]
        inicio = min(max(float(inicio), minimo), maximo)   # el ejemplo, dentro del rango
        d = 0 if ficha["enteras"][n] else 2                # sin decimales si la variable es entera
        ayuda = f"En el entrenamiento: de {numero(minimo, d)} a {numero(maximo, d)}"
        if v in ficha["valores"]:
            # Pocos valores posibles, como el plazo: se eligen de una lista.
            lista = ficha["valores"][v]
            cerca = min(lista, key=lambda x: abs(x - inicio))     # el de la lista más cercano
            datos[v] = lado.selectbox(etiqueta(v), lista, index=lista.index(cerca), help=ayuda)
        elif ficha["enteras"][n]:
            # Números enteros, como la edad: el campo sube y baja de uno en uno.
            datos[v] = lado.number_input(etiqueta(v), int(minimo), int(maximo), int(round(inicio)),
                                         step=1, help=ayuda)
        else:
            # Números con decimales, como el ingreso.
            datos[v] = lado.number_input(etiqueta(v), minimo, maximo, inicio, help=ayuda)
    # width="stretch" hace que el botón ocupe todo el ancho del formulario.
    enviar = st.form_submit_button("Calcular", width="stretch")

if enviar:
    datos = calcular(dict(datos))                          # añade las variables calculadas
    # predecir espera una lista de valores por variable; aquí cada lista tiene uno solo.
    salida = predecir(modelo, ficha, {v: [x] for v, x in datos.items()})[0]
    st.divider()
    if ficha["activaciones"][-1] == "sigmoid" and salida.size == 1:
        probabilidad = float(salida[0])                    # clasificación binaria: una probabilidad
        st.metric(RESULTADO, numero(100 * probabilidad, 1) + " %")   # en porcentaje, un decimal
        st.progress(probabilidad)                          # una barra que se llena según la cifra
    elif ficha["activaciones"][-1] == "softmax":
        # Varias clases: una probabilidad por clase, de la más alta a la más baja.
        for clase in np.argsort(-salida):
            st.write(f"Clase {clase}: {numero(100 * salida[clase], 1)} %")
    else:
        st.metric(RESULTADO, numero(float(salida[0])))    # regresión: un número, dos decimales
    for v in CALCULADAS:                                   # lo que la aplicación calculó sola
        st.caption(f"{etiqueta(v)}, calculada: {numero(datos[v], 4).rstrip('0').rstrip(',')}")
