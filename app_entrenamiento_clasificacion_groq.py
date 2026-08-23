#!/usr/bin/env python3
"""Interfaz Flask para entrenar y usar clasificadores K-NN e ID3.

Instalación:
    pip install flask pandas scikit-learn joblib groq python-dotenv truststore
Ejecución:
    python app_entrenamiento_clasificacion_groq.py
"""


import json
import os
from pathlib import Path
import importlib.util
import subprocess
import sys
from uuid import uuid4


DEPENDENCIAS = {
    "flask": "flask", "pandas": "pandas", "sklearn": "scikit-learn",
    "joblib": "joblib", "groq": "groq", "dotenv": "python-dotenv",
    "truststore": "truststore",
}
faltantes = [paquete for modulo, paquete in DEPENDENCIAS.items()
             if importlib.util.find_spec(modulo) is None]
if faltantes:
    print("Instalando dependencias necesarias:", ", ".join(faltantes))
    subprocess.check_call([sys.executable, "-m", "pip", "install", *faltantes])

# Cargar variables de entorno del archivo .env
from dotenv import load_dotenv
load_dotenv()

import joblib
import pandas as pd
from flask import Flask, flash, redirect, render_template_string, request, url_for
import truststore

# Usa los certificados raíz confiables de Windows para las conexiones HTTPS a Groq.
truststore.inject_into_ssl()
from groq import Groq
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "modelos_generados"
UPLOADS_DIR = BASE_DIR / "archivos_subidos"
MODELS_DIR.mkdir(exist_ok=True)
UPLOADS_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["SECRET_KEY"] = "cambia-esta-clave-en-produccion"
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

# Llama 3.3 70B fue retirado de los planes free/developer de Groq el 16/08/2026.
# Se usa el reemplazo oficial; puede sobrescribirse con la variable GROQ_MODEL.
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")

FORMULARIO_CARGA_AUTOMATICA = """
<section class='card'>
  <h2>Entrenar modelo</h2>
  <p class='help'>Carga un CSV. Se usará automáticamente la última columna como clase, K-NN como algoritmo y 30% de los datos para prueba.</p>
  <form method='post' enctype='multipart/form-data'>
    <div class='field'><label>Conjunto de datos (CSV)</label><input name='dataset' type='file' accept='.csv' required></div>
    <p><button type='submit'>Cargar, entrenar y guardar modelo</button></p>
  </form>
</section>
"""

PAGE = """
<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Laboratorio de clasificación</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7fb;color:#1c2638;font-family:Arial,sans-serif}.bar{background:#172554;color:#fff;padding:20px max(24px,calc((100% - 1050px)/2));display:flex;gap:24px;align-items:center}.bar h1{font-size:20px;margin:0}.bar a{color:#dbeafe;text-decoration:none;font-weight:bold}.bar a:hover{color:#fff}.container{max-width:1050px;margin:32px auto;padding:0 24px}.card{background:#fff;border-radius:12px;padding:28px;box-shadow:0 4px 18px #17255418;margin-bottom:24px}h2{margin-top:0;color:#172554}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:18px}.field{display:flex;flex-direction:column;gap:7px}label{font-weight:bold}input,select,button{font:inherit;padding:10px;border-radius:7px;border:1px solid #b9c5d8}button,.button{background:#2563eb;color:white;border:0;cursor:pointer;font-weight:bold;padding:11px 18px;text-decoration:none;border-radius:7px;display:inline-block}button:hover,.button:hover{background:#1d4ed8}.help{color:#52627a;font-size:.9em}.flash{padding:12px;border-radius:8px;background:#fee2e2;color:#991b1b;margin-bottom:18px}.result{background:#eff6ff;border-left:5px solid #2563eb;padding:16px;border-radius:6px}table{border-collapse:collapse;width:100%;margin-top:12px}td,th{padding:9px;border-bottom:1px solid #dbe3ef;text-align:left}code{background:#eef2ff;padding:2px 5px;border-radius:4px}@media(max-width:550px){.bar{flex-wrap:wrap}}
</style></head><body>
<nav class="bar"><h1>Laboratorio de Clasificación</h1><a href="{{ url_for('entrenar') }}">Entrenar</a><a href="{{ url_for('clasificar') }}">Clasificar</a></nav>
<main class="container">{% with messages=get_flashed_messages() %}{% for message in messages %}<div class="flash">{{ message }}</div>{% endfor %}{% endwith %}{{ content|safe }}</main>
</body></html>
"""


def page(content, **context):
    return render_template_string(PAGE, content=render_template_string(content, **context))


def model_files():
    return sorted(MODELS_DIR.glob("*.joblib"), key=lambda p: p.name.lower())


def read_csv(path):
    try:
        return pd.read_csv(path)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def detectar_columna_objetivo(data):
    """Elige una columna categórica con suficientes ejemplos por clase."""
    candidatas = []
    for columna in data.columns:
        serie = data[columna].astype(str)
        conteos = serie.value_counts()
        if 2 <= len(conteos) < len(data) and conteos.min() >= 2:
            # Se prefieren las columnas de texto: normalmente representan la clase.
            prioridad = 0 if not pd.api.types.is_numeric_dtype(data[columna]) else 1
            candidatas.append((prioridad, len(conteos), columna))
    if not candidatas:
        raise ValueError(
            "No se detectó una columna de clase válida. Debe tener al menos dos "
            "categorías y dos ejemplos por categoría."
        )
    return min(candidatas)[2]


def crear_explicacion_respaldo(artifact, prediccion, probabilidades):
    """Crea una explicación biológica local para evitar un recuadro vacío."""
    algoritmo = artifact["algorithm"]
    probabilidad = None
    if probabilidades:
        probabilidad = probabilidades.get(str(prediccion))

    resultado = f"El modelo {algoritmo} clasificó la flor como {prediccion}"
    if probabilidad:
        resultado += f" con una probabilidad de {probabilidad}"
    resultado += ". "

    resultado += (
        "Desde la biología, esta identificación se basa en la morfología floral: "
        "la combinación de longitud y ancho de sépalos y pétalos se parece más al "
        f"patrón de {prediccion} que al de las otras especies."
    )
    return resultado


def explicar_clasificacion(artifact, valores, prediccion, probabilidades):
    """Genera una explicación breve con IA o utiliza una explicación de respaldo."""
    from dotenv import load_dotenv
    load_dotenv(override=True)  # Forzar recarga

    explicacion_respaldo = crear_explicacion_respaldo(
        artifact, prediccion, probabilidades
    )
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return explicacion_respaldo

    contexto = {
        "algoritmo": artifact["algorithm"],
        "variable_objetivo": artifact["target"],
        "valores_ingresados": valores,
        "clase_predicha": str(prediccion),
        "probabilidades_del_clasificador": probabilidades,
    }
    try:
        client = Groq(api_key=api_key)
        instrucciones = (
            "Actúa como un experto en biología y machine learning. Explica en español "
            "el resultado de la clasificación de una flor del género Iris para una "
            "persona sin conocimientos técnicos. Interpreta la longitud y el ancho de "
            "los sépalos y pétalos como características de su morfología floral y "
            "relaciónalas con la especie predicha. Escribe un solo párrafo de 2 o 3 "
            "oraciones y un máximo de 70 palabras. Menciona la especie, la probabilidad "
            "más alta y, de forma sencilla, cómo el modelo de machine learning llegó al "
            "resultado. No repitas todos los datos, no uses títulos, listas, Markdown, "
            "asteriscos ni negritas. No cambies la predicción ni inventes mediciones o "
            "características que no estén respaldadas por los datos. Datos del resultado:\n"
            + json.dumps(contexto, ensure_ascii=False)
        )
        respuesta = client.chat.completions.create(
            model=GROQ_MODEL,
            temperature=0.6,
            max_completion_tokens=500,
            reasoning_effort="low",
            include_reasoning=False,
            messages=[{"role": "user", "content": instrucciones}],
        )
        contenido = respuesta.choices[0].message.content or ""
        texto = contenido.strip()
        # La página muestra texto normal, por lo que se elimina cualquier Markdown
        # que el modelo pudiera agregar y se compacta la respuesta en un solo párrafo.
        texto = texto.replace("**", "").replace("*", "")
        texto = " ".join(texto.split())
        return texto or explicacion_respaldo
    except Exception:
        return explicacion_respaldo


@app.route("/")
def index():
    return redirect(url_for("entrenar"))


@app.route("/entrenar", methods=["GET", "POST"])
def entrenar():
    if request.method == "POST":
        archivo = request.files.get("dataset")
        algoritmo = "knn"
        holdout = 30
        if not archivo or not archivo.filename.lower().endswith(".csv"):
            flash("Selecciona un archivo CSV válido.")
            return redirect(url_for("entrenar"))
        if algoritmo not in {"knn", "id3"}:
            flash("Selecciona un algoritmo válido.")
            return redirect(url_for("entrenar"))
        path = UPLOADS_DIR / f"{uuid4().hex}_{secure_filename(archivo.filename)}"
        archivo.save(path)
        try:
            data = read_csv(path).dropna()
            objetivo = detectar_columna_objetivo(data)
            if objetivo not in data.columns:
                raise ValueError("Indica una columna objetivo existente.")
            X = data.drop(columns=[objetivo])
            y = data[objetivo].astype(str)
            if X.empty or y.nunique() < 2:
                raise ValueError("El dataset necesita atributos y al menos dos clases.")
            # Los atributos categóricos se convierten a números y se guardan los codificadores.
            encoders = {}
            for col in X.columns:
                if not pd.api.types.is_numeric_dtype(X[col]):
                    encoder = LabelEncoder()
                    X[col] = encoder.fit_transform(X[col].astype(str))
                    encoders[col] = encoder
            if len(data) < 6:
                raise ValueError("El dataset debe contener al menos 6 filas válidas.")
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=holdout / 100, random_state=42, stratify=y
            )
            if algoritmo == "knn":
                vecinos = min(5, len(X_train))
                modelo = KNeighborsClassifier(n_neighbors=vecinos)
                nombre_algoritmo = f"K-NN ({vecinos} vecinos)"
            else:
                modelo = DecisionTreeClassifier(criterion="entropy", random_state=42)
                nombre_algoritmo = "Árbol de decisión ID3"
            modelo.fit(X_train, y_train)
            pred = modelo.predict(X_test)
            accuracy = accuracy_score(y_test, pred)
            reporte = classification_report(y_test, pred, output_dict=True, zero_division=0)
            clases_matriz = sorted(y.unique())
            matriz_confusion = confusion_matrix(y_test, pred, labels=clases_matriz).tolist()
            stem = secure_filename(request.form.get("nombre", "") or path.stem)
            model_name = f"{stem}_{algoritmo}.joblib"
            artifact = {"model": modelo, "features": list(X.columns), "encoders": encoders,
                        "algorithm": nombre_algoritmo, "target": objetivo}
            joblib.dump(artifact, MODELS_DIR / model_name)
            return page("""
                <section class='card'><h2>Modelo entrenado correctamente</h2><div class='result'>
                <strong>{{ algorithm }}</strong> guardado como <code>{{ filename }}</code><br>
                Exactitud (porcentaje de prueba: {{ holdout }}%): <strong>{{ '%.2f'|format(accuracy * 100) }}%</strong></div>
                <h3>Resultados por clase</h3><table><tr><th>Clase</th><th>Precisión</th><th>Exhaustividad</th><th>Medida F1</th></tr>
                {% for clase, valores in report.items() if clase not in ['accuracy', 'macro avg', 'weighted avg'] %}<tr><td>{{ clase }}</td><td>{{ '%.2f'|format(valores['precision']) }}</td><td>{{ '%.2f'|format(valores['recall']) }}</td><td>{{ '%.2f'|format(valores['f1-score']) }}</td></tr>{% endfor %}</table>
                <h3>Matriz de confusión</h3><p class='help'>Filas: clase real. Columnas: clase predicha.</p><table><tr><th>Real / Predicha</th>{% for clase in matrix_labels %}<th>{{ clase }}</th>{% endfor %}</tr>{% for clase, fila in matrix_rows %}<tr><th>{{ clase }}</th>{% for cantidad in fila %}<td>{{ cantidad }}</td>{% endfor %}</tr>{% endfor %}</table>
                <p><a class='button' href='{{ url_for("clasificar", modelo=filename) }}'>Clasificar un nuevo ejemplo</a></p></section>""", algorithm=nombre_algoritmo, filename=model_name, holdout=holdout, accuracy=accuracy, report=reporte, matrix_labels=clases_matriz, matrix_rows=zip(clases_matriz, matriz_confusion))
        except Exception as error:
            flash(f"No fue posible entrenar el modelo: {error}")
            return redirect(url_for("entrenar"))
    return page(FORMULARIO_CARGA_AUTOMATICA)
    return page("""
        <section class='card'><h2>Entrenar modelo</h2><p class='help'>Carga un CSV. Al elegirlo, se detectan sus columnas para indicar la variable que se desea predecir.</p>
        <form method='post' enctype='multipart/form-data'><div class='grid'>
          <div class='field'><label>Nombre del modelo</label><input name='nombre' placeholder='Ejemplo: iris_agosto'><span class='help'>Opcional.</span></div>
          <div class='field'><label>Algoritmo</label><select name='algoritmo'><option value='knn'>K vecinos más cercanos (K-NN)</option><option value='id3'>Árbol de decisión ID3</option></select></div>
          <div class='field'><label>Conjunto de datos (CSV)</label><input id='dataset' name='dataset' type='file' accept='.csv' required></div>
          <div class='field'><label>Columna objetivo (clase)</label><select id='objetivo' name='objetivo' required><option value=''>Primero selecciona un CSV</option></select></div>
          <div class='field'><label>Porcentaje de prueba (%)</label><input name='holdout' type='number' min='5' max='89' value='30' required><span class='help'>Porcentaje reservado para la evaluación.</span></div>
        </div><p><button type='submit'>Entrenar y guardar modelo</button></p></form></section>
        <script>document.getElementById('dataset').addEventListener('change', async function(){let f=this.files[0], s=document.getElementById('objetivo');s.innerHTML='';if(!f)return;let t=await f.text(), h=t.split(/\\r?\\n/)[0];let cols=h.split(',');cols.forEach(c=>{let o=document.createElement('option');o.value=c.trim().replace(/^"|"$/g,'');o.textContent=o.value;s.appendChild(o)})})</script>""")


@app.route("/clasificar", methods=["GET", "POST"])
def clasificar():
    models = model_files()
    selected = request.values.get("modelo")
    if request.method == "POST":
        try:
            path = MODELS_DIR / Path(selected or "").name
            if path not in models:
                raise ValueError("Selecciona un modelo existente.")
            artifact = joblib.load(path)
            row = {}
            valores_ingresados = {}
            for feature in artifact["features"]:
                value = request.form.get(f"feature_{feature}", "").strip()
                if not value:
                    raise ValueError(f"El atributo '{feature}' es obligatorio.")
                if feature in artifact["encoders"]:
                    encoder = artifact["encoders"][feature]
                    if value not in encoder.classes_:
                        raise ValueError(f"'{value}' no es un valor permitido para {feature}.")
                    row[feature] = encoder.transform([value])[0]
                else:
                    row[feature] = float(value)
                    if row[feature] < 0:
                        raise ValueError(f"El atributo '{feature}' no puede ser negativo.")
                valores_ingresados[feature] = value
            prediction = artifact["model"].predict(pd.DataFrame([row], columns=artifact["features"]))[0]
            probabilidades = None
            if hasattr(artifact["model"], "predict_proba"):
                valores = artifact["model"].predict_proba(
                    pd.DataFrame([row], columns=artifact["features"])
                )[0]
                probabilidades = {
                    str(clase): f"{probabilidad * 100:.2f}%"
                    for clase, probabilidad in zip(artifact["model"].classes_, valores)
                }
            explicacion = explicar_clasificacion(
                artifact, valores_ingresados, prediction, probabilidades
            )
            return page("""
                <section class='card'><h2>Resultado de clasificación</h2>
                <div class='result'>Modelo: <strong>{{ algorithm }}</strong><br>
                Clase predicha: <strong>{{ prediction }}</strong></div>
                {% if probabilities %}<h3>Confianza del clasificador</h3><table><tr><th>Clase</th><th>Probabilidad</th></tr>{% for clase, probabilidad in probabilities.items() %}<tr><td>{{ clase }}</td><td>{{ probabilidad }}</td></tr>{% endfor %}</table>{% endif %}
                <h3>Explicación biológica del resultado</h3><div class='result'>{{ explanation }}</div>
                <p><a class='button' href='{{ url_for("clasificar", modelo=model) }}'>Clasificar otro ejemplo</a></p></section>""",
                algorithm=artifact["algorithm"], prediction=prediction, probabilities=probabilidades,
                explanation=explicacion, model=path.name)
            return page("""<section class='card'><h2>Resultado de clasificación</h2><div class='result'>Modelo: <strong>{{ algorithm }}</strong><br>Clase predicha: <strong>{{ prediction }}</strong></div><p><a class='button' href='{{ url_for("clasificar", modelo=model) }}'>Clasificar otro ejemplo</a></p></section>""", algorithm=artifact["algorithm"], prediction=prediction, model=path.name)
        except Exception as error:
            flash(f"No fue posible clasificar: {error}")
            return redirect(url_for("clasificar", modelo=selected))
    artifact = None
    if selected:
        try:
            artifact = joblib.load(MODELS_DIR / Path(selected).name)
        except Exception:
            flash("No se pudo abrir ese modelo.")
    return page("""
        <section class='card'><h2>Clasificar nuevo ejemplo</h2>{% if not models %}<p>Aún no hay modelos. <a href='{{ url_for("entrenar") }}'>Entrena uno primero.</a></p>{% else %}
        <form method='get' class='grid'><div class='field'><label>Modelo guardado</label><select name='modelo' onchange='this.form.submit()'><option value=''>Selecciona un modelo</option>{% for m in models %}<option value='{{ m.name }}' {% if selected==m.name %}selected{% endif %}>{{ m.name }}</option>{% endfor %}</select></div></form>
        {% if artifact %}<hr><p class='help'>Algoritmo: {{ artifact.algorithm }} · Variable objetivo: {{ labels.get(artifact.target, artifact.target) }}</p><form method='post'><input type='hidden' name='modelo' value='{{ selected }}'><div class='grid'>{% for feature in artifact.features %}<div class='field'><label>{{ labels.get(feature, feature) }}</label>{% if feature in artifact.encoders %}<select name='feature_{{ feature }}' required>{% for value in artifact.encoders[feature].classes_ %}<option value='{{ value }}'>{{ value }}</option>{% endfor %}</select>{% else %}<input type='number' step='any' min='0' name='feature_{{ feature }}' required>{% endif %}</div>{% endfor %}</div><p><button type='submit'>Clasificar</button></p></form>{% endif %}{% endif %}</section>""", models=models, selected=selected, artifact=artifact, labels={"sepal length (cm)": "Longitud del sépalo (cm)", "sepal width (cm)": "Ancho del sépalo (cm)", "petal length (cm)": "Longitud del pétalo (cm)", "petal width (cm)": "Ancho del pétalo (cm)", "species": "Especie"})


@app.errorhandler(413)
def too_large(error):
    flash("El archivo excede el límite de 10 MB.")
    return redirect(url_for("entrenar"))


if __name__ == "__main__":
    app.run(debug=True)
