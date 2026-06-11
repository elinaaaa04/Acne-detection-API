from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi import Request

from fastapi.templating import Jinja2Templates

from fastapi.responses import HTMLResponse


from prometheus_client import Counter
from prometheus_client import Histogram
from prometheus_client import generate_latest

from torchvision import transforms
from PIL import Image
import cv2
import numpy as np

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

import torch
import torch.nn as nn
import timm

import os
import uuid
import shutil
import time

# ==================================================
# CONFIG
# ==================================================

MODEL_PATH = "best_model.pth"
RESULTS_DIR = "results"

os.makedirs(
    RESULTS_DIR,
    exist_ok=True
)

NUM_CLASSES = 4

CLASS_NAMES = {
    0: "No Acne",
    1: "Mild Acne",
    2: "Moderate Acne",
    3: "Severe Acne"
}

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ==================================================
# FASTAPI
# ==================================================

app = FastAPI(
    
    title="Acne Detection API",
    version="1.0.0"
)

templates = Jinja2Templates(
    directory="templates"
)

app.mount(
    "/results",
    StaticFiles(directory="results"),
    name="results"
)

from fastapi.staticfiles import StaticFiles
# ==================================================
# METRICS
# ==================================================

REQUEST_COUNTER = Counter(
    "api_requests_total",
    "Total API requests"
)

PREDICTION_COUNTER = Counter(
    "predictions_total",
    "Predictions by severity",
    ["severity"]
)

PREDICTION_TIME = Histogram(
    "prediction_duration_seconds",
    "Prediction duration"
)

ERROR_COUNTER = Counter(
    "prediction_errors_total",
    "Prediction errors"
)

# ==================================================
# MODEL
# ==================================================

print("Loading model...")

model = timm.create_model(
    "efficientnet_b0",
    pretrained=False,
    num_classes=NUM_CLASSES
)

model.classifier = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(1280, NUM_CLASSES)
)

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE
)

model.load_state_dict(state_dict)

model.to(DEVICE)
model.eval()

print("Model loaded successfully")

# ==================================================
# IMAGE TRANSFORM
# ==================================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ==================================================
# HELPERS
# ==================================================

def estimate_treatment(severity: int):

    if severity == 0:
        return {
            "months": "0",
            "cost": "0 RUB"
        }

    if severity == 1:
        return {
            "months": "1-3",
            "cost": "10000-30000 RUB"
        }

    if severity == 2:
        return {
            "months": "4-8",
            "cost": "30000-70000 RUB"
        }

    return {
        "months": "8-12",
        "cost": "70000-150000 RUB"
    }


def predict_image(image_path: str):

    image = Image.open(image_path).convert("RGB")

    tensor = transform(image)

    tensor = tensor.unsqueeze(0)

    tensor = tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        severity = torch.argmax(
            probabilities,
            dim=1
        ).item()

        confidence = probabilities.max().item()

    return severity, confidence

def generate_gradcam(
    image_path: str,
    predicted_class: int
):

    image_bgr = cv2.imread(image_path)

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    image_rgb = cv2.resize(
        image_rgb,
        (224, 224)
    )

    rgb_float = image_rgb.astype(
        np.float32
    ) / 255.0

    tensor = transform(
        Image.fromarray(image_rgb)
    )

    tensor = tensor.unsqueeze(0)

    tensor = tensor.to(DEVICE)

    target_layer = model.conv_head

    cam = GradCAM(
        model=model,
        target_layers=[target_layer]
    )

    grayscale_cam = cam(
        input_tensor=tensor
    )[0]

    visualization = show_cam_on_image(
        rgb_float,
        grayscale_cam,
        use_rgb=True
    )

    cam_filename = (
        f"cam_{uuid.uuid4()}.jpg"
    )

    cam_path = os.path.join(
        RESULTS_DIR,
        cam_filename
    )

    cv2.imwrite(
        cam_path,
        cv2.cvtColor(
            visualization,
            cv2.COLOR_RGB2BGR
        )
    )

    return cam_path

# ==================================================
# ROUTES
# ==================================================

@app.get("/")
def root():

    return {
        "service": "Acne Detection API",
        "status": "running"
    }


@app.get(
    "/ui",
    response_class=HTMLResponse
)
def ui(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )

@app.get("/health")
def health():

    return {
        "status": "ok"
    }


@app.get("/metrics")
def metrics():

    return Response(
        generate_latest(),
        media_type="text/plain"
    )


@app.post("/predict")
def predict(file: UploadFile = File(...)):

    REQUEST_COUNTER.inc()

    start_time = time.time()

    try:

        os.makedirs(
            "uploads",
            exist_ok=True
        )

        file_path = os.path.join(
            "uploads",
            f"{uuid.uuid4()}.jpg"
        )

        with open(file_path, "wb") as buffer:

            shutil.copyfileobj(
                file.file,
                buffer
            )

        severity, confidence = predict_image(
            file_path
        )

        gradcam_path = generate_gradcam(
    file_path,
    severity
)

        PREDICTION_COUNTER.labels(
            severity=str(severity)
        ).inc()

        PREDICTION_TIME.observe(
            time.time() - start_time
        )

        treatment = estimate_treatment(
            severity
        )

        return JSONResponse(
            content={
                "severity_id": severity,
                "severity_name": CLASS_NAMES[severity],
                "confidence": round(
                    confidence,
                    4
                ),
                "estimated_treatment_months": treatment["months"],
                "estimated_cost": treatment["cost"],

                "gradcam_image": (
                    "http://127.0.0.1:8000/results/"
                    + os.path.basename(gradcam_path)
                )
            }
        )

    except Exception as e:

        ERROR_COUNTER.inc()

        return JSONResponse(
            status_code=500,
            content={
                "error": str(e)
            }
        )
    