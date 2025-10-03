from diffusers import StableDiffusionImg2ImgPipeline
import torch

# Cargar modelo
pipe = StableDiffusionImg2ImgPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
print("Torch device available:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")
print("Pipe está en:", pipe.device)
