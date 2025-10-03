"""
app.py
Script principal para estilización de video con Stable Diffusion XL
RTX 2070 optimizado con control térmico
"""

import cv2
import torch
import numpy as np
import time
from diffusers import StableDiffusionXLImg2ImgPipeline, AutoencoderKL
from PIL import Image
import imageio

# Importar utilidades personalizadas
from utils.thermal_manager import GPUThermalManager, emergency_stop_if_too_hot
from utils.strength_control import (
    calculate_dynamic_strength, 
    plot_strength_curve,
    apply_strength_preset,
    STRENGTH_PRESETS
)
from utils.video_helpers import (
    cleanup_gpu_memory,
    get_quality_settings,
    calculate_video_stats,
    print_video_info
)


# =========================
# Configuración del dispositivo
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Torch device: {device}")

if device.type == "cuda":
    # Configuración conservadora para RTX 2070
    torch.cuda.set_per_process_memory_fraction(0.9)
    torch.cuda.empty_cache()
    
    gpu_props = torch.cuda.get_device_properties(0)
    print(f"📱 GPU: {torch.cuda.get_device_name(0)}")
    print(f"🔧 VRAM total: {gpu_props.total_memory / 1e9:.1f}GB")
    print(f"🔧 VRAM disponible: {gpu_props.total_memory * 0.9 / 1e9:.1f}GB")


# =========================
# Inicializar Manager Térmico
# =========================
thermal_manager = GPUThermalManager(
    max_temp=77,          # RTX 2070 tiende a calentarse
    check_interval=5,     # Verificar cada 5 segundos
    cool_down_time=30     # Esperar 30s durante enfriamiento
)


# =========================
# Cargar Pipeline Stable Diffusion XL
# =========================
print("🎨 Cargando Stable Diffusion XL...")

pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16,
    variant="fp16",
    use_safetensors=True
).to(device)

# Optimizaciones críticas para RTX 2070 (8GB VRAM)
print("⚙️  Aplicando optimizaciones para RTX 2070...")
pipe.enable_attention_slicing()           # Reduce uso de memoria
pipe.enable_model_cpu_offload()           # Offload dinámico a CPU

# Activar xFormers si está disponible (CRÍTICO para RTX 2070)
try:
    pipe.enable_xformers_memory_efficient_attention()
    print("✅ xFormers activado")
except Exception as e:
    print(f"⚠️  xFormers no disponible: {e}")
    print("    Recomendación: pip install xformers==0.0.22.post7")

# VAE mejorado para mejor calidad
print("🎨 Cargando VAE optimizado...")
pipe.vae = AutoencoderKL.from_pretrained(
    "madebyollin/sdxl-vae-fp16-fix",
    torch_dtype=torch.float16
).to(device)

print("✅ Pipeline cargado correctamente\n")


# =========================
# Función principal de procesamiento
# =========================
def stylize_video_with_thermal_control(
    input_video, 
    output_video, 
    prompt,
    strength_start=0.2, 
    strength_peak=0.4, 
    strength_end=0.3,
    peak_position=0.6, 
    scale_factor=1.0,
    quality_mode="balanced",
    pause_every_n_frames=10, 
    pause_duration=2
):
    """
    Estiliza video con control térmico y strength dinámico
    
    Args:
        input_video: Ruta del video de entrada
        output_video: Ruta del video de salida
        prompt: Prompt de Stable Diffusion
        strength_start: Strength inicial (0.1-0.4 recomendado)
        strength_peak: Strength máximo (0.3-0.5 recomendado)
        strength_end: Strength final (0.1-0.4 recomendado)
        peak_position: Posición del pico (0.0-1.0, ej: 0.6)
        scale_factor: Factor de escala del video (0.0-1.0)
        quality_mode: Calidad ("preview", "balanced", "quality", "premium")
        pause_every_n_frames: Pausas cada N frames para enfriamiento
        pause_duration: Duración de pausa en segundos
    """
    
    # Obtener configuración de calidad
    quality_settings = get_quality_settings(quality_mode)
    num_steps = quality_settings['steps']
    
    # Iniciar monitoreo térmico
    print("🌡️  Iniciando monitoreo térmico...")
    thermal_manager.start_monitoring()
    
    # Abrir video
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        print(f"❌ No se pudo abrir el video: {input_video}")
        return
    
    # Calcular estadísticas del video
    stats = calculate_video_stats(cap, scale_factor)
    
    # Mostrar información
    print_video_info(stats, quality_settings)
    plot_strength_curve(
        stats['total_frames'], 
        strength_start, 
        strength_peak, 
        strength_end, 
        peak_position
    )
    
    # Crear writer
    writer = imageio.get_writer(output_video, fps=stats['fps'])
    
    # Procesar primer frame
    ret, prev_frame = cap.read()
    if not ret:
        print("❌ No se pudo leer el primer frame")
        cap.release()
        return
    
    prev_frame = cv2.resize(prev_frame, (stats['process_width'], stats['process_height']))
    prev_frame_rgb = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2RGB)
    
    # Calcular strength inicial
    current_strength = calculate_dynamic_strength(
        0, stats['total_frames'], 
        strength_start, strength_peak, strength_end, peak_position
    )
    
    print(f"🎬 Procesando primer fotograma (strength: {current_strength})...")
    thermal_manager.wait_if_hot()
    
    # Generar primer frame
    prev_image = pipe(
        prompt=prompt,
        image=Image.fromarray(prev_frame_rgb),
        strength=current_strength,
        num_inference_steps=num_steps,
        guidance_scale=7.5
    ).images[0]
    
    frame_bgr = cv2.cvtColor(np.array(prev_image).astype(np.uint8), cv2.COLOR_RGB2BGR)
    writer.append_data(frame_bgr)
    cleanup_gpu_memory(device)
    
    # Procesar resto de frames
    frame_count = 1
    start_time = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.resize(frame, (stats['process_width'], stats['process_height']))
        
        # Calcular strength dinámico
        current_strength = calculate_dynamic_strength(
            frame_count, stats['total_frames'],
            strength_start, strength_peak, strength_end, peak_position
        )
        
        # Verificar temperatura
        thermal_manager.wait_if_hot()
        
        # Generar frame estilizado
        stylized = pipe(
            prompt=prompt,
            image=prev_image,
            strength=current_strength,
            num_inference_steps=num_steps,
            guidance_scale=7.5
        ).images[0]
        
        frame_bgr = cv2.cvtColor(np.array(stylized).astype(np.uint8), cv2.COLOR_RGB2BGR)
        writer.append_data(frame_bgr)
        
        prev_image = stylized
        frame_count += 1
        
        # Pausa programada para enfriamiento
        if frame_count % pause_every_n_frames == 0:
            elapsed = time.time() - start_time
            fps_actual = frame_count / elapsed
            eta = (stats['total_frames'] - frame_count) / fps_actual / 60
            
            print(f"\n📊 Frame {frame_count}/{stats['total_frames']} "
                  f"({frame_count/stats['total_frames']*100:.1f}%) - "
                  f"Strength: {current_strength:.3f} - "
                  f"ETA: {eta:.1f}min - "
                  f"GPU: {thermal_manager.current_temp}°C")
            
            cleanup_gpu_memory(device)
            print(f"🧊 Pausa de enfriamiento ({pause_duration}s)...")
            time.sleep(pause_duration)
    
    # Finalizar
    cap.release()
    writer.close()
    thermal_manager.stop_monitoring()
    cleanup_gpu_memory(device)
    
    total_time = time.time() - start_time
    print(f"\n✅ Video completado en {total_time/60:.1f} minutos")
    print(f"✅ Guardado en: {output_video}")
    print(f"📈 Strength varió: {strength_start} → {strength_peak} → {strength_end}")


# =========================
# Ejecución principal
# =========================
if __name__ == "__main__":
    # Verificar temperatura inicial
    initial_temp = thermal_manager.get_gpu_temperature()
    if initial_temp:
        print(f"🌡️  Temperatura inicial GPU: {initial_temp}°C")
        if initial_temp > 85:
            print("🚨 GPU muy caliente! Espera a que baje de 80°C")
            exit(1)
    
    # Aplicar preset
    start, peak, end = apply_strength_preset("moderado")
    
    # Procesar video
    stylize_video_with_thermal_control(
        input_video="./ballenas.mp4",
        output_video="./yubarta_new_model_premium.mp4",
        prompt="A majestic whale leaping out of the ocean, surrounded by fantastical marine creatures, "
               "illustrated in the style of Ernst Haeckel, intricate details, scientific illustration "
               "with ornamental symmetry, vibrant ocean tones, surreal atmosphere, bioluminescent "
               "patterns in the water, elegant natural forms",
        strength_start=start,
        strength_peak=peak,
        strength_end=end,
        peak_position=0.6,
        scale_factor=0.8,
        quality_mode="premium",
        pause_every_n_frames=5,
        pause_duration=5
    )