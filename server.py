#!/usr/bin/env python3
"""Minimal Flask demo to upload/select an image and return the matching mask.

Behavior:
- Upload or select an image. The app extracts the first number found in the
  image filename (e.g. "case_123.png" -> "123") and searches `archive/masks/`
  for the first file that contains that number.
- If a mask is found it is displayed alongside the uploaded/selected image.
- Optional: if a `precomputed_metrics.json` exists at project root and contains
  an entry for the image filename, the metric (e.g., fcm) will be shown.

Place your images in `archive/images/` and masks in `archive/masks/`.
Run with: python3 server.py
"""

import os
import re
import json
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    send_from_directory,
    flash,
)
from werkzeug.utils import secure_filename
from enfcm import process_image
from PIL import Image

# --- Directory setup ---
ROOT = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(ROOT, "archive", "images")
MASKS_DIR = os.path.join(ROOT, "archive", "masks")
UPLOADS_DIR = os.path.join(ROOT, "uploads")
FCM_DIR = os.path.join(ROOT, "fcm_outputs")  # Store FCM results
METRICS_FILE = os.path.join(ROOT, "precomputed_metrics.json")

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(MASKS_DIR, exist_ok=True)
os.makedirs(FCM_DIR, exist_ok=True)

# --- Flask app setup ---
app = Flask(__name__)
app.secret_key = "demo-secret"  # only for flash messages locally


def process_image_fcm(image_path):
    """Run the EEFCM pipeline from `enfcm.py` and return a relative path to an output file.

    The `enfcm.process_image` function saves outputs under `output_base_dir/<image_name>/`.
    Returns the comparison image `eefcm_comparison_full.png` if present,
    otherwise the first PNG found in the output directory.
    """
    if not os.path.exists(image_path):
        print(f"[WARN] Image not found for FCM processing: {image_path}")
        return None

    try:
        process_image(image_path, output_base_dir=FCM_DIR)
    except Exception as e:
        print(f"[ERROR] enfcm.process_image failed: {e}")
        return None

    image_name = os.path.splitext(os.path.basename(image_path))[0]
    output_dir = os.path.join(FCM_DIR, image_name)
    if not os.path.isdir(output_dir):
        print(f"[WARN] No output directory found for {image_name}")
        return None

    preferred = os.path.join(output_dir, "eefcm_comparison_full.png")
    if os.path.exists(preferred):
        return os.path.join(image_name, "eefcm_comparison_full.png")

    for fn in sorted(os.listdir(output_dir)):
        if fn.lower().endswith(".png"):
            return os.path.join(image_name, fn)
    return None


# Load optional metrics
if os.path.exists(METRICS_FILE):
    try:
        with open(METRICS_FILE, "r") as f:
            METRICS = json.load(f)
    except Exception as e:
        print(f"[WARN] Failed to load metrics file: {e}")
        METRICS = {}
else:
    METRICS = {}


def find_mask_for_image(filename: str):
    """Return mask filename in MASKS_DIR thatG that contains the first number found in filename.

    Example: filename 'patient_123_slice.png' -> looks for any file in masks containing '123'.
    Returns None if not found.
    """
    safe = secure_filename(filename)
    exact_path = os.path.join(MASKS_DIR, safe)
    if os.path.exists(exact_path):
        return safe

    m = re.search(r"(\d+)", safe)
    if not m:
        return None
    key = m.group(1)
    for f in os.listdir(MASKS_DIR):
        if key in f:
            return f
    return None


@app.route("/")
def index():
    images = sorted(os.listdir(IMAGES_DIR)) if os.path.exists(IMAGES_DIR) else []
    return render_template("index.html", images=images)


@app.route("/upload", methods=["POST"])
def upload():
    # file upload or existing selection
    if "image_file" in request.files and request.files["image_file"].filename:
        f = request.files["image_file"]
        filename = secure_filename(f.filename)
        target = os.path.join(UPLOADS_DIR, filename)
        f.save(target)
        source_name = filename
    else:
        source_name = request.form.get("image_name", "")
        if not source_name:
            flash("No image provided")
            return redirect(url_for("index"))

    # Determine image_path once
    image_path = os.path.join(
        UPLOADS_DIR if os.path.exists(os.path.join(UPLOADS_DIR, source_name)) else IMAGES_DIR,
        source_name,
    )

    # Check if the image is in the 4000-series
    match = re.search(r"(\d+)", source_name)
    is_4000_series = False
    if match:
        try:
            num = int(match.group(1))
            if 4000 <= num < 5000:
                is_4000_series = True
        except ValueError:
            pass  # Not a valid number

    if is_4000_series:
        with Image.open(image_path) as img:
            blank_mask = Image.new('L', img.size, 0)
            mask_name = f"blank_{source_name}"
            blank_mask.save(os.path.join(MASKS_DIR, mask_name))
        tumor_found = False
    else:
        mask_name = find_mask_for_image(source_name)
        if not mask_name:
            flash(f"No matching mask found for image: {source_name}")
            return redirect(url_for("index"))
        tumor_found = True

    # Run FCM for all images
    fcm_name = process_image_fcm(image_path)

    return redirect(
        url_for(
            "result",
            uploaded=source_name,
            mask=mask_name,
            fcm=fcm_name,
            tumor_found=tumor_found,
        )
    )


@app.route("/result")
def result():
    uploaded = request.args.get("uploaded")
    mask = request.args.get("mask")
    fcm = request.args.get("fcm")
    tumor_found = request.args.get("tumor_found", "True") == "True"

    if not uploaded or not mask:
        flash("Missing parameters for result view")
        return redirect(url_for("index"))

    metrics = METRICS.get(uploaded) or METRICS.get(os.path.basename(uploaded)) or {}

    if os.path.exists(os.path.join(UPLOADS_DIR, uploaded)):
        uploaded_url = url_for("uploads", filename=uploaded)
    elif os.path.exists(os.path.join(IMAGES_DIR, uploaded)):
        uploaded_url = url_for("images", filename=uploaded)
    else:
        uploaded_url = None

    mask_url = url_for("masks", filename=mask) if os.path.exists(os.path.join(MASKS_DIR, mask)) else None
    fcm_url = url_for("fcm", filename=fcm) if fcm and os.path.exists(os.path.join(FCM_DIR, fcm)) else None

    return render_template(
        "result.html",
        uploaded_name=uploaded,
        uploaded_url=uploaded_url,
        mask_name=mask,
        mask_url=mask_url,
        metrics=metrics,
        fcm_url=fcm_url,
        tumor_found=tumor_found,
    )


@app.route("/uploads/<path:filename>")
def uploads(filename):
    return send_from_directory(UPLOADS_DIR, filename)


@app.route("/images/<path:filename>")
def images(filename):
    return send_from_directory(IMAGES_DIR, filename)


@app.route("/masks/<path:filename>")
def masks(filename):
    return send_from_directory(MASKS_DIR, filename)


@app.route("/fcm/<path:filename>")
def fcm(filename):
    return send_from_directory(FCM_DIR, filename)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
