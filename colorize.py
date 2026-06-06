import cv2
import os
import logging
from modelscope.outputs import OutputKeys
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

# Suppress overly verbose warnings from modelscope
logging.getLogger('modelscope').setLevel(logging.ERROR)

# ===== LOAD MODEL ONLY ONCE =====
print("Loading DDColor model... (This will download ~1.5GB on the first run, please wait)")
try:
    img_colorization = pipeline(Tasks.image_colorization, model='damo/cv_ddcolor_image-colorization')
    print("DDColor model loaded successfully!")
except Exception as e:
    print(f"Error loading DDColor model: {e}")
    img_colorization = None

# ===== FUNCTION =====
def colorize_image(input_path, output_path):
    if img_colorization is None:
        print("Model not loaded, skipping colorization.")
        return

    try:
        # Run inference
        result = img_colorization(input_path)
        
        # Save output
        cv2.imwrite(output_path, result[OutputKeys.OUTPUT_IMG])
    except Exception as e:
        print(f"Error during colorization: {e}")