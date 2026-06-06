from flask import Flask, render_template, request
import os
import cv2
import numpy as np

from colorize import colorize_image
from caption import generate_caption

app = Flask(__name__)

# ===== FOLDERS =====
UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULT_FOLDER"] = RESULT_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# ===== HISTORY =====
history = []


# ===== ENHANCEMENT MODEL SETUP =====
try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
    
    print("Initializing Real-ESRGAN model...")
    esr_model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    # The upsampler will automatically download the weights from GitHub
    upsampler = RealESRGANer(
        scale=4,
        model_path='https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
        model=esr_model,
        tile=400, # Use tiling to avoid Out-Of-Memory errors
        tile_pad=10,
        pre_pad=0,
        half=False
    )
    print("Real-ESRGAN initialized!")
except ImportError:
    print("Real-ESRGAN libraries not found. Will use fallback enhancement.")
    upsampler = None
except Exception as e:
    print(f"Error initializing Real-ESRGAN: {e}")
    upsampler = None


# ===== IMAGE ENHANCEMENT =====
def enhance_image(input_path, output_path):

    img = cv2.imread(input_path)

    if img is None:
        print("Enhancement image not found")
        return

    try:
        if upsampler is not None:
            # AI Super Resolution Upscale (clean, sharp, noise-free)
            output, _ = upsampler.enhance(img, outscale=2)
            cv2.imwrite(output_path, output)
            return
    except Exception as e:
        print(f"AI Enhancement failed: {e}. Falling back to basic upscale.")

    # FALLBACK: Gentle upscale without the "crunchy" artifacts
    img = cv2.resize(img, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LANCZOS4)
    
    # Gentle contrast only, no heavy sharpening or weird denoising
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    cv2.imwrite(output_path, img)


# ===== HOME =====
@app.route("/", methods=["GET", "POST"])
def index():

    global history

    if request.method == "POST":

        try:

            print("POST request received")

            if "image" not in request.files:
                return render_template(
                    "index.html",
                    history=history
                )

            file = request.files["image"]

            if file.filename == "":
                return render_template(
                    "index.html",
                    history=history
                )

            # ===== SAVE INPUT =====
            filename = file.filename

            input_path = os.path.join(
                app.config["UPLOAD_FOLDER"],
                filename
            )

            file.save(input_path)

            input_image = "uploads/" + filename

            # ===== COLORIZATION =====
            colorized_name = "colorized_" + filename

            colorized_path = os.path.join(
                app.config["RESULT_FOLDER"],
                colorized_name
            )

            colorize_image(
                input_path,
                colorized_path
            )

            # ===== ENHANCEMENT =====
            enhanced_name = "enhanced_" + filename

            enhanced_path = os.path.join(
                app.config["RESULT_FOLDER"],
                enhanced_name
            )

            enhance_image(
                colorized_path,
                enhanced_path
            )

            # ===== CAPTION =====
            caption = generate_caption(
                enhanced_path
            )

            # ===== HISTORY SAVE =====
            history.insert(0, {
                "input": input_image,
                "colorized": "results/" + colorized_name,
                "enhanced": "results/" + enhanced_name,
                "caption": caption
            })

            # KEEP ONLY LAST 5
            history = history[:5]

            return render_template(
                "index.html",

                input_image=input_image,

                colorized_image="results/" + colorized_name,

                enhanced_image="results/" + enhanced_name,

                caption=caption,

                history=history
            )

        except Exception as e:

            print("ERROR:", str(e))

            return f"""
            <h1>ERROR</h1>
            <p>{str(e)}</p>
            """

    return render_template(
        "index.html",
        history=history
    )


# ===== RUN =====
if __name__ == "__main__":
    app.run(debug=True)