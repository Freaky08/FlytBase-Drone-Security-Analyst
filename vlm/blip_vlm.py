from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image

class VLMAnalyzer:
    def __init__(self, model_name="Salesforce/blip-image-captioning-base"):
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name)

    def analyze(self, image_path: str) -> str:
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(image, return_tensors="pt")
        output = self.model.generate(**inputs)
        return self.processor.decode(output[0], skip_special_tokens=True)
