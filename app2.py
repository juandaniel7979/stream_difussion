import cv2
import torch
import numpy as np
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image
import imageio
from types import SimpleNamespace
from RAFT.core.raft import RAFT
from RAFT.core.utils.utils import InputPadder

# =========================
# Inicialización pipeline
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Torch device available:", device)

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    safety_checker=None  # ⚠️ desactiva filtro NSFW
)
pipe = pipe.to(device)

try:
    pipe.enable_xformers_memory_efficient_attention()
    print("✅ XFormers activado")
except:
    print("⚠️ No se pudo activar XFormers")

# =========================
# Inicialización RAFT
# =========================
raft_args = SimpleNamespace(small=False, mixed_precision=False, alternate_corr=False)
raft_model = RAFT(raft_args).to(device)
state_dict = torch.load("./models/raft-sintel.pth", map_location=device)
new_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
raft_model.load_state_dict(new_state_dict, strict=True)
raft_model.eval()

# =========================
# Funciones utilitarias
# =========================
def to_tensor(pic):
    arr = np.array(pic) if not isinstance(pic, np.ndarray) else pic
    arr = arr.astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2,0,1)

def to_pil(tensor):
    arr = tensor.detach().cpu().permute(1,2,0).numpy()
    arr = np.clip(arr*255,0,255).astype(np.uint8)
    return Image.fromarray(arr)

def compute_flow(img1, img2):
    img1 = to_tensor(img1).unsqueeze(0).to(device)
    img2 = to_tensor(img2).unsqueeze(0).to(device)
    padder = InputPadder(img1.shape)
    img1, img2 = padder.pad(img1, img2)
    with torch.no_grad():
        _, flow_up = raft_model(img1, img2, iters=20, test_mode=True)
    return flow_up[0].permute(1,2,0).cpu().numpy()

# =========================
# Función de procesamiento de video
# =========================
def stylize_video(input_video, output_video, prompt, strength=0.7, scale_factor=1.0):
    cap = cv2.VideoCapture(input_video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(3) * scale_factor), int(cap.get(4) * scale_factor)

    writer = imageio.get_writer(output_video, fps=fps)

    ret, prev_frame = cap.read()
    if not ret:
        print("❌ No se pudo leer el primer frame")
        return
    prev_frame = cv2.resize(prev_frame, (w, h))
    prev_frame_rgb = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2RGB)

    # Primer frame sin optical flow
    prev_image = pipe(prompt, image=Image.fromarray(prev_frame_rgb), strength=strength).images[0]

    frame_bgr = cv2.cvtColor(np.array(prev_image).astype(np.uint8), cv2.COLOR_RGB2BGR)
    writer.append_data(frame_bgr)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (w, h))
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Optical flow si quieres integrarlo después
        # flow = compute_flow(prev_frame_rgb, frame_rgb)

        # Frame anterior estilizado como init_image
        stylized = pipe(prompt, image=prev_image, strength=strength).images[0]
        frame_bgr = cv2.cvtColor(np.array(stylized).astype(np.uint8), cv2.COLOR_RGB2BGR)
        writer.append_data(frame_bgr)

        prev_image = stylized
        prev_frame_rgb = frame_rgb

    cap.release()
    writer.close()
    print(f"✅ Video guardado en {output_video}")

# =========================
# Ejemplo de ejecución
# =========================
if __name__ == "__main__":
    stylize_video(
        input_video="./input.mp4",
        output_video="./output_stylized.mp4",
        prompt="pop art dali-style masterpiece brilliant surrealist color fish bird octopus snakes vibrant",
        strength=0.6
    )
