"""
=============================================================================
DETECTOR EPP - Version Web (Flask)
Misma logica de deteccion del script original (epp_simple.py), pero adaptada
para recibir fotogramas desde la camara del NAVEGADOR (no de una webcam local)
y devolver los resultados como JSON, para poder correr en un servidor en la
nube (Render) sin acceso a hardware de camara ni a una ventana de escritorio.
=============================================================================
"""

import base64
import time

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from ultralytics import YOLO

app = Flask(__name__)

# ── CONFIGURACIÓN ────────────────────────────────────────────────────────
CONFIANZA_MIN = 0.45
MODELO        = "yolov8n.pt"
CLASE_PERSONA = 0

print("Cargando YOLOv8n... (puede tardar la primera vez)")
modelo = YOLO(MODELO)
print("Modelo listo.")


# =============================================================================
# CASCO BLANCO (idéntico al script original epp_simple.py)
# =============================================================================
def detectar_casco(roi):
    if roi is None or roi.size == 0:
        return False, 0.0

    h = roi.shape[0]
    zona = roi[0:int(h * 0.18), :]
    if zona.size == 0 or zona.shape[0] < 5:
        return False, 0.0

    hsv = cv2.cvtColor(zona, cv2.COLOR_BGR2HSV)
    mask_brillo = cv2.inRange(hsv, (0, 0, 200), (180, 45, 255))

    b, g, r = cv2.split(zona)
    bgr_max = np.maximum(np.maximum(b, g), r).astype(np.int16)
    bgr_min = np.minimum(np.minimum(b, g), r).astype(np.int16)
    chroma = (bgr_max - bgr_min).astype(np.uint8)
    mask_neutro = cv2.inRange(chroma, 0, 25)

    mask = cv2.bitwise_and(mask_brillo, mask_neutro)

    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                     cv2.CHAIN_APPROX_SIMPLE)
    area_max = 0
    for cnt in contornos:
        area_max = max(area_max, cv2.contourArea(cnt))

    total = zona.shape[0] * zona.shape[1]
    pct = cv2.countNonZero(mask) / total

    ancho_zona = zona.shape[1]
    tercio = max(ancho_zona // 3, 1)
    mask_izq = mask[:, 0:tercio]
    mask_der = mask[:, ancho_zona - tercio:]
    pct_izq = cv2.countNonZero(mask_izq) / mask_izq.size
    pct_der = cv2.countNonZero(mask_der) / mask_der.size
    simetria_ok = pct_izq >= 0.05 and pct_der >= 0.05

    region_ok = area_max > (total * 0.01)
    detectado = pct >= 0.18 and region_ok and simetria_ok

    return detectado, round(pct, 3)


# =============================================================================
# CHALECO NARANJA-SALMON (idéntico al script original epp_simple.py)
# =============================================================================
def detectar_chaleco(roi):
    if roi is None or roi.size == 0:
        return False, 0.0

    h = roi.shape[0]
    zona = roi[int(h * 0.25):int(h * 0.85), :]
    if zona.size == 0:
        return False, 0.0

    hsv = cv2.cvtColor(zona, cv2.COLOR_BGR2HSV)

    mask1 = cv2.inRange(hsv, (0, 120, 160), (6, 255, 255))
    mask2 = cv2.inRange(hsv, (170, 120, 160), (180, 255, 255))
    mask3 = cv2.inRange(hsv, (8, 130, 150), (20, 255, 255))

    mask = cv2.bitwise_or(mask1, mask2)
    mask = cv2.bitwise_or(mask, mask3)

    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

    total = zona.shape[0] * zona.shape[1]
    pct = cv2.countNonZero(mask) / total

    return pct >= 0.08, round(pct, 3)


def decodificar_imagen(data_url):
    """Convierte un dataURL 'data:image/jpeg;base64,...' enviado por el
    navegador en una imagen OpenCV (BGR)."""
    header, encoded = data_url.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/detect", methods=["POST"])
def detect():
    t0 = time.time()
    data = request.get_json(silent=True)
    if not data or "image" not in data:
        return jsonify({"error": "Falta el campo 'image'"}), 400

    frame = decodificar_imagen(data["image"])
    if frame is None:
        return jsonify({"error": "No se pudo decodificar la imagen"}), 400

    resultados = modelo.predict(
        source=frame, conf=CONFIANZA_MIN, classes=[CLASE_PERSONA], verbose=False
    )

    personas = []
    tiene_casco = False
    tiene_chaleco = False

    for res in resultados:
        for caja in res.boxes:
            x1, y1, x2, y2 = map(int, caja.xyxy[0])
            conf = float(caja.conf[0])
            roi = frame[max(0, y1):y2, max(0, x1):x2]

            casco_ok, pct_c = detectar_casco(roi)
            chaleco_ok, pct_ch = detectar_chaleco(roi)

            if casco_ok:
                tiene_casco = True
            if chaleco_ok:
                tiene_chaleco = True

            personas.append({
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "conf": round(conf, 3),
                "casco_ok": casco_ok, "pct_casco": pct_c,
                "chaleco_ok": chaleco_ok, "pct_chaleco": pct_ch,
            })

    faltantes = []
    if personas:
        if not tiene_casco:
            faltantes.append("casco")
        if not tiene_chaleco:
            faltantes.append("chaleco")

    return jsonify({
        "personas": personas,
        "n_personas": len(personas),
        "tiene_casco": tiene_casco,
        "tiene_chaleco": tiene_chaleco,
        "faltantes": faltantes,
        "ms": round((time.time() - t0) * 1000),
    })


if __name__ == "__main__":
    # Solo para pruebas locales. En Render se usa gunicorn (ver Procfile).
    app.run(host="0.0.0.0", port=5000, debug=True)
