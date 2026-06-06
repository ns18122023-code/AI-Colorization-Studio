from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch

# Load larger, more accurate model
print("Loading BLIP Large captioning model...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large")

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)


def generate_caption(image_path):
    try:
        image = Image.open(image_path).convert("RGB")

        # Add a text prompt to guide the model to be more descriptive
        inputs = processor(image, text="a detailed color photograph of", return_tensors="pt").to(device)

        # Use beam search with tuned parameters for higher accuracy and detail
        out = model.generate(
            **inputs,
            max_length=50,
            min_length=10,
            num_beams=7,          # improves accuracy significantly
            repetition_penalty=1.5, # prevents repeating phrases
            early_stopping=True
        )

        caption = processor.decode(out[0], skip_special_tokens=True)
        return caption
    except Exception as e:
        print(f"Error generating caption: {e}")
        return "Could not generate caption."
