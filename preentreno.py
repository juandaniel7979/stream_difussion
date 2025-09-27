import torch
from diffusers import StableDiffusionPipeline

print("CUDA disponible:", torch.cuda.is_available())
pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
print("Modelo cargado:", pipe is not None)

