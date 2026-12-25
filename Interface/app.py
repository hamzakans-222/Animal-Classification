from io import BytesIO
from pathlib import Path

import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR.parent / "best_model.pth"
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}
MAX_UPLOAD_BYTES = 12 * 1024 * 1024

# Ordre créé par ImageFolder pendant l'entraînement.
CLASS_NAMES = [
    "Buffalo",
    "Chien",
    "Rhino",
    "Zebra",
    "chat",
    "chevale",
    "coq",
    "ecureuil",
    "elephant",
    "mouton",
    "papillon",
    "spider",
    "vache",
]

app = Flask(__name__, template_folder=str(BASE_DIR))
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")

checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
    CLASS_NAMES = checkpoint.get("class_names", CLASS_NAMES)
    if model.fc.out_features != len(CLASS_NAMES):
        model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
else:
    state_dict = checkpoint

model.load_state_dict(state_dict)
model = model.to(device)
model.eval()

preprocess = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)


@app.get("/")
def home():
    return render_template("interface.html")


@app.get("/interface.css")
def stylesheet():
    return send_from_directory(BASE_DIR, "interface.css")


@app.get("/interface.js")
def javascript():
    return send_from_directory(BASE_DIR, "interface.js")


@app.post("/predict")
def predict():
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return jsonify(error="Choisissez une image avant de lancer la classification."), 400

    extension = uploaded.filename.rsplit(".", 1)[-1].lower() if "." in uploaded.filename else ""
    if extension not in ALLOWED_EXTENSIONS:
        return jsonify(error="Format non pris en charge. Utilisez JPG, PNG, WEBP ou BMP."), 400

    try:
        image = Image.open(BytesIO(uploaded.read())).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return jsonify(error="Le fichier sélectionné ne contient pas une image lisible."), 400

    image_tensor = preprocess(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(model(image_tensor), dim=1)[0]

    count = min(3, len(CLASS_NAMES))
    scores, indices = torch.topk(probabilities, k=count)
    results = [
        {"class_name": CLASS_NAMES[index], "score": round(float(score) * 100, 1)}
        for score, index in zip(scores.cpu().tolist(), indices.cpu().tolist())
    ]
    return jsonify(prediction=results[0], alternatives=results[1:])


@app.errorhandler(413)
def upload_too_large(_error):
    return jsonify(error="L'image est trop volumineuse. La taille maximale est de 12 Mo."), 413


if __name__ == "__main__":
    print(f"Modèle chargé sur {device}. Interface : http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
