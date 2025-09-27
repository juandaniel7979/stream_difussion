
import cv2
import torch
import numpy as np
from diffusers import StableDiffusionImg2ImgPipeline
from torchvision.transforms import ToTensor, ToPILImage

# Configuración del pipeline
device = "cuda" if torch.cuda.is_available() else "cpu"
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5", 
    torch_dtype=torch.float16
).to(device)

# Prompt de prueba
prompt = "pop art dali-style masterpiece brilliant surrealist color fish bird octopus snakes vibrant"
strength = 0.46  # 0.3 = más parecido al video original, 0.8 = más creativo

# Lectura de video
cap = cv2.VideoCapture("input.mp4")
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Configuración de salida
out = cv2.VideoWriter("output.mp4", cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

to_tensor = ToTensor()
to_pil = ToPILImage()

frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Procesando {frame_count} frames...")

frame_num = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_num += 1
    print(f"Frame {frame_num}/{frame_count}")

    # Convertir frame a formato PIL
    pil_image = to_pil(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    # Pasar frame por el pipeline
    result = pipe(
        prompt=prompt,
        image=pil_image,
        strength=strength,
        guidance_scale=7.5,
    ).images[0]

    # Convertir de vuelta a OpenCV (BGR)
    result_frame = cv2.cvtColor(np.array(result), cv2.COLOR_RGB2BGR)

    # 🔹 Asegurar tamaño correcto para el VideoWriter
    result_frame = cv2.resize(result_frame, (width, height))

    # Escribir frame en el video final
    out.write(result_frame)

cap.release()
out.release()
print("✅ Video generado: output.mp4")
