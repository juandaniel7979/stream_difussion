import cv2
import torch
import numpy as np
import time
import psutil
import subprocess
import threading
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image
import imageio
from types import SimpleNamespace
from RAFT.core.raft import RAFT
from RAFT.core.utils.utils import InputPadder

class GPUThermalManager:
    def __init__(self, max_temp=82, check_interval=10, cool_down_time=30):
        self.max_temp = max_temp
        self.check_interval = check_interval
        self.cool_down_time = cool_down_time
        self.should_pause = False
        self.monitoring = False
        self.current_temp = 0
        
    def get_gpu_temperature(self):
        """Obtiene temperatura de GPU usando nvidia-smi"""
        try:
            result = subprocess.run([
                'nvidia-smi', '--query-gpu=temperature.gpu', 
                '--format=csv,noheader,nounits'
            ], capture_output=True, text=True, timeout=5)
            
            if result.returncode == 0:
                temp = int(result.stdout.strip())
                return temp
            else:
                print("⚠️ No se pudo obtener temperatura GPU")
                return None
        except Exception as e:
            print(f"❌ Error obteniendo temperatura: {e}")
            return None
    
    def monitor_temperature(self):
        """Monitorea temperatura en hilo separado"""
        self.monitoring = True
        while self.monitoring:
            temp = self.get_gpu_temperature()
            if temp is not None:
                self.current_temp = temp
                print(f"🌡️  GPU: {temp}°C", end='\r', flush=True)
                
                if temp >= self.max_temp:
                    if not self.should_pause:
                        print(f"\n🔥 TEMPERATURA ALTA: {temp}°C - PAUSANDO...")
                        self.should_pause = True
                elif temp <= self.max_temp - 5:  # Histeresis de 5°C
                    if self.should_pause:
                        print(f"\n❄️  Temperatura bajó a {temp}°C - REANUDANDO...")
                        self.should_pause = False
            
            time.sleep(self.check_interval)
    
    def start_monitoring(self):
        """Inicia monitoreo en hilo separado"""
        monitor_thread = threading.Thread(target=self.monitor_temperature, daemon=True)
        monitor_thread.start()
        return monitor_thread
    
    def stop_monitoring(self):
        """Detiene monitoreo"""
        self.monitoring = False
    
    def wait_if_hot(self):
        """Pausa ejecución si GPU está muy caliente"""
        while self.should_pause:
            print(f"🧊 Esperando enfriamiento... {self.current_temp}°C")
            time.sleep(self.cool_down_time)

# =========================
# Configuración con límites térmicos
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Torch device available:", device)

# Configurar límites de memoria y frecuencia
if device.type == "cuda":
    # Limitar memoria GPU al 80%
    torch.cuda.set_per_process_memory_fraction(0.9)
    # Vaciar cache al inicio
    torch.cuda.empty_cache()
    
    print(f"🔧 VRAM disponible: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB")
    print(f"🔧 Límite configurado: {torch.cuda.get_device_properties(0).total_memory * 0.9 / 1e9:.1f}GB")

# Inicializar manager térmico
thermal_manager = GPUThermalManager(max_temp=82, check_interval=5)

# Pipeline con configuraciones conservadoras
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
    safety_checker=None
)
pipe = pipe.to(device)

# Configuraciones para reducir carga térmica
if device.type == "cuda":
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("✅ XFormers activado")
    except:
        print("⚠️ No se pudo activar XFormers")
    
    # Configurar scheduler para diferentes niveles de calidad
    # CALIDAD vs VELOCIDAD: Ajusta según necesites
    inference_steps_options = {
        "preview": 8,      # Rápido para pruebas (2-3 seg/frame)
        "balanced": 15,    # Balance calidad/velocidad (4-6 seg/frame)  
        "quality": 25,     # Alta calidad (7-10 seg/frame)
        "premium": 50      # Máxima calidad (12-20 seg/frame)
    }
    
    # Por defecto usa "balanced" (15 pasos)
    pipe.scheduler.num_inference_steps = inference_steps_options["balanced"]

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
# Funciones utilitarias actualizadas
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

def calculate_dynamic_strength(frame_idx, total_frames, strength_start, 
                               strength_peak, strength_end, peak_position):
    """
    Calcula strength dinámico que sube hasta un pico y luego baja
    IMPORTANTE: Strength debe mantenerse entre 0.1-0.6 para preservar la imagen original
    
    Args:
        frame_idx: Índice del frame actual (0-based)
        total_frames: Total de frames en el video
        strength_start: Strength inicial (ej: 0.2 - cambios muy sutiles)
        strength_peak: Strength máximo (ej: 0.5 - máximo recomendado)
        strength_end: Strength final (ej: 0.3 - estabilización)
        peak_position: Posición del pico (0.0-1.0, ej: 0.6 = 60% del video)
    
    Returns:
        float: Valor de strength para el frame actual (limitado entre 0.1-0.6)
    """
    # Normalizar posición del frame (0.0 a 1.0)
    progress = frame_idx / max(1, total_frames - 1)
    
    if progress <= peak_position:
        # Fase ascendente: interpolación suave de start a peak
        local_progress = progress / peak_position
        # Usar función cuadrática para subida más suave
        strength = strength_start + (strength_peak - strength_start) * (local_progress ** 0.8)
    else:
        # Fase descendente: interpolación suave de peak a end
        local_progress = (progress - peak_position) / (1.0 - peak_position)
        # Usar función cuadrática inversa para bajada más suave
        strength = strength_peak + (strength_end - strength_peak) * (local_progress ** 1.2)
    
    # LÍMITE CRÍTICO: Nunca superar 0.6 ni bajar de 0.1
    strength = max(0.1, min(0.6, strength))
    
    return round(strength, 3)


def plot_strength_curve(total_frames, strength_start, strength_peak, 
                       strength_end, peak_position):
    """
    Muestra preview de la curva de strength
    
    Args:
        total_frames: Total de frames
        strength_start: Strength inicial
        strength_peak: Strength máximo
        strength_end: Strength final
        peak_position: Posición del pico (0.0-1.0)
        
    Returns:
        list: Lista con los valores de strength para cada frame
    """
    # Validar que total_frames sea positivo
    if total_frames <= 0:
        print("⚠️  ADVERTENCIA: total_frames debe ser mayor a 0")
        return []
    
    strengths = []
    for i in range(total_frames):
        s = calculate_dynamic_strength(i, total_frames, strength_start, 
                                      strength_peak, strength_end, peak_position)
        strengths.append(s)
    
    print(f"📈 CURVA DE STRENGTH PREVIEW (RANGOS SEGUROS):")
    print(f"   🎯 Inicio: {strength_start} → Pico: {strength_peak} → Final: {strength_end}")
    print(f"   🎯 Pico en frame: {int(total_frames * peak_position)} ({peak_position*100:.0f}%)")
    print(f"   ⚠️  IMPORTANTE: Strength limitado entre 0.1-0.6 para preservar imagen original")
    
    # Verificar si los valores están en rango seguro
    if strength_peak > 0.6:
        print(f"   🚨 ADVERTENCIA: strength_peak={strength_peak} será limitado a 0.6")
    if strength_start < 0.1:
        print(f"   🚨 ADVERTENCIA: strength_start={strength_start} será elevado a 0.1")
    if strength_end < 0.1:
        print(f"   🚨 ADVERTENCIA: strength_end={strength_end} será elevado a 0.1")
    
    # Mostrar algunos puntos clave (protegido contra índices fuera de rango)
    if total_frames > 0:
        key_points = [
            0, 
            min(int(total_frames * 0.25), total_frames - 1),
            min(int(total_frames * peak_position), total_frames - 1),
            min(int(total_frames * 0.75), total_frames - 1),
            total_frames - 1
        ]
        
        # Eliminar duplicados manteniendo orden
        seen = set()
        unique_points = []
        for point in key_points:
            if point not in seen and point < len(strengths):
                seen.add(point)
                unique_points.append(point)
        
        for point in unique_points:
            s = strengths[point]
            progress = point / max(1, total_frames - 1) * 100
            status = "🔥" if s >= 0.4 else "🟡" if s >= 0.25 else "🟢"
            print(f"   Frame {point:3d} ({progress:3.0f}%): strength = {s:.3f} {status}")
    
    # Mostrar rango solo si hay valores
    if strengths:
        print(f"   📊 Rango real aplicado: {min(strengths):.3f} - {max(strengths):.3f}")
    
    return strengths


def apply_strength_preset(preset_name):
    """
    Aplica un preset predefinido de strength
    
    Args:
        preset_name: Nombre del preset ("sutil", "moderado", "intenso", "construccion")
        
    Returns:
        tuple: (start, peak, end) valores de strength
    """
    if preset_name in STRENGTH_PRESETS:
        preset = STRENGTH_PRESETS[preset_name]
        print(f"🎨 Aplicando preset '{preset_name}': {preset['description']}")
        return preset["start"], preset["peak"], preset["end"]
    else:
        print(f"❌ Preset '{preset_name}' no encontrado. Disponibles: {list(STRENGTH_PRESETS.keys())}")
        return 0.3, 0.45, 0.3  # Default moderado

# =========================
# Función de procesamiento con control térmico
# =========================
def make_divisible_by_16(dimension):
    """
    Redondea una dimensión al múltiplo de 16 más cercano
    Requerido para compatibilidad con codecs de video
    """
    return int(np.ceil(dimension / 16) * 16)

def cleanup_gpu_memory():
    """Limpia memoria GPU"""
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

# =========================
# Función de procesamiento con control térmico y strength dinámico
# =========================
def stylize_video_with_thermal_control(input_video, output_video, prompt, 
                                     strength_start=0.2, strength_peak=0.4, strength_end=0.3,
                                     peak_position=0.7, scale_factor=1.0, 
                                     quality_mode="balanced",  # "preview", "balanced", "quality", "premium"
                                     pause_every_n_frames=10, pause_duration=2):
    """
    Versión con control térmico, pausas programadas y strength dinámico SEGURO
    
    Args:
        strength_start: Strength inicial (0.1-0.4 recomendado - ej: 0.2)
        strength_peak: Strength máximo (0.3-0.5 recomendado - ej: 0.4) 
        strength_end: Strength final (0.1-0.4 recomendado - ej: 0.3)
        peak_position: Posición del pico (0.0-1.0, ej: 0.6 = pico al 60% del video)
        quality_mode: Nivel de calidad vs velocidad
            - "preview": 8 pasos (2-3 seg/frame) - Solo para pruebas
            - "balanced": 15 pasos (4-6 seg/frame) - Recomendado ⭐
            - "quality": 25 pasos (7-10 seg/frame) - Alta calidad  
            - "premium": 50 pasos (12-20 seg/frame) - Máxima calidad
        
    IMPORTANTE: Todos los valores de strength se limitan automáticamente a 0.1-0.6
    para preservar la imagen original. Recomendado mantenerse en 0.2-0.4
    """
    
    # Configurar número de pasos según calidad deseada
    steps_map = {
        "preview": 8,
        "balanced": 15, 
        "quality": 25,
        "premium": 50
    }
    
    num_steps = steps_map.get(quality_mode, 15)
    estimated_time_per_frame = {
        "preview": "2-3 seg",
        "balanced": "4-6 seg", 
        "quality": "7-10 seg",
        "premium": "12-20 seg"
    }
    
    print(f"🎨 Modo de calidad: {quality_mode}")
    print(f"🔧 Pasos de inferencia: {num_steps}")
    print(f"⏱️  Tiempo estimado por frame: {estimated_time_per_frame[quality_mode]}")
    # Iniciar monitoreo térmico
    print("🌡️  Iniciando monitoreo térmico...")
    thermal_manager.start_monitoring()
    
    cap = cv2.VideoCapture(input_video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Obtener dimensiones originales
    orig_w = int(cap.get(3))
    orig_h = int(cap.get(4))
    
    # Aplicar scale_factor
    scaled_w = int(orig_w * scale_factor)
    scaled_h = int(orig_h * scale_factor)
    
    # Ajustar a múltiplos de 16 para compatibilidad con codecs
    w = make_divisible_by_16(scaled_w)
    h = make_divisible_by_16(scaled_h)
    
    if w != scaled_w or h != scaled_h:
        print(f"📐 Ajustando resolución: {scaled_w}x{scaled_h} → {w}x{h} (múltiplo de 16)")
    
    print(f"📊 Resolución original: {orig_w}x{orig_h}")
    print(f"📊 Resolución de procesamiento: {w}x{h}")
    print(f"📊 Procesando {total_frames} fotogramas a {fps:.1f} FPS")
    
    # Mostrar preview de la curva de strength
    plot_strength_curve(total_frames, strength_start, strength_peak, strength_end, peak_position)
    
    writer = imageio.get_writer(output_video, fps=fps)

    ret, prev_frame = cap.read()
    if not ret:
        print("❌ No se pudo leer el primer frame")
        return
    
    prev_frame = cv2.resize(prev_frame, (w, h))
    prev_frame_rgb = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2RGB)

    # Primer frame con strength inicial
    current_strength = calculate_dynamic_strength(0, total_frames, strength_start, strength_peak, strength_end, peak_position)
    print(f"🎬 Procesando primer fotograma (strength: {current_strength})...")
    thermal_manager.wait_if_hot()  # Verificar temperatura antes de empezar
    
    prev_image = pipe(
        prompt, 
        image=Image.fromarray(prev_frame_rgb), 
        strength=current_strength,
        num_inference_steps=num_steps,  # Usar pasos configurados
        guidance_scale=7.5
    ).images[0]

    frame_bgr = cv2.cvtColor(np.array(prev_image).astype(np.uint8), cv2.COLOR_RGB2BGR)
    writer.append_data(frame_bgr)
    
    cleanup_gpu_memory()

    frame_count = 1
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.resize(frame, (w, h))
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Calcular strength dinámico para este frame
        current_strength = calculate_dynamic_strength(frame_count, total_frames, 
                                                    strength_start, strength_peak, 
                                                    strength_end, peak_position)

        # Verificar temperatura antes de procesar
        thermal_manager.wait_if_hot()
        
        # Procesar frame con strength dinámico
        stylized = pipe(
            prompt, 
            image=prev_image, 
            strength=current_strength,
            num_inference_steps=num_steps,  # Usar pasos configurados
            guidance_scale=7.5
        ).images[0]
        
        frame_bgr = cv2.cvtColor(np.array(stylized).astype(np.uint8), cv2.COLOR_RGB2BGR)
        writer.append_data(frame_bgr)

        prev_image = stylized
        prev_frame_rgb = frame_rgb
        frame_count += 1

        # Pausa programada cada N frames para enfriar
        if frame_count % pause_every_n_frames == 0:
            elapsed = time.time() - start_time
            fps_actual = frame_count / elapsed
            eta = (total_frames - frame_count) / fps_actual / 60
            
            print(f"\n📊 Frame {frame_count}/{total_frames} "
                  f"({frame_count/total_frames*100:.1f}%) - "
                  f"Strength: {current_strength:.3f} - Steps: {num_steps} - "
                  f"ETA: {eta:.1f}min - GPU: {thermal_manager.current_temp}°C")
            
            cleanup_gpu_memory()
            print(f"🧊 Pausa de enfriamiento ({pause_duration}s)...")
            time.sleep(pause_duration)

    cap.release()
    writer.close()
    thermal_manager.stop_monitoring()
    cleanup_gpu_memory()
    
    total_time = time.time() - start_time
    print(f"✅ Video completado en {total_time/60:.1f} minutos")
    print(f"✅ Guardado en {output_video}")
    print(f"📈 Strength varió de {strength_start} → {strength_peak} → {strength_end} (limitado 0.1-0.6)")

# =========================
# Presets recomendados para diferentes efectos
# =========================
STRENGTH_PRESETS = {
    "sutil": {
        "start": 0.15, "peak": 0.25, "end": 0.2,
        "description": "Cambios muy ligeros, preserva casi todo el original"
    },
    "moderado": {
        "start": 0.2, "peak": 0.35, "end": 0.25, 
        "description": "Balance perfecto entre estilo y preservación"
    },
    "intenso": {
        "start": 0.25, "peak": 0.45, "end": 0.3,
        "description": "Máximo cambio sin perder la imagen original"
    },
    "chancleteo": {
        "start": 0.35, "peak": 0.55, "end": 0.3,
        "description": "Máximo cambio sin perder la imagen original"
    },
    "construccion": {
        "start": 0.15, "peak": 0.4, "end": 0.2,
        "description": "Construcción dramática con final sutil"
    }
}



# =========================
# Función adicional para casos simples
# =========================
# def stylize_video_simple_dynamic(input_video, output_video, prompt, 
#                                 strength_range=(0.2, 0.4, 0.3), peak_at=0.6):
#     """
#     Versión simplificada solo con strength dinámico SEGURO (sin control térmico)
    
#     Args:
#         strength_range: Tupla (inicio, pico, final) - RECOMENDADO: (0.2, 0.4, 0.3)
#         peak_at: Posición del pico (0.0-1.0) - ej: 0.6 = 60% del video
        
#     RANGOS SEGUROS RECOMENDADOS:
#         - Sutil: (0.15, 0.25, 0.2)     # Cambios muy ligeros
#         - Moderado: (0.2, 0.35, 0.25)  # Cambios equilibrados  
#         - Intenso: (0.25, 0.45, 0.3)   # Máximo sin perder original
#     """
#     strength_start, strength_peak, strength_end = strength_range
    
#     cap = cv2.VideoCapture(input_video)
#     fps = cap.get(cv2.CAP_PROP_FPS)
#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
#     # Obtener y ajustar dimensiones
#     orig_w = int(cap.get(3))
#     orig_h = int(cap.get(4))
#     w = make_divisible_by_16(orig_w)
#     h = make_divisible_by_16(orig_h)
    
#     if w != orig_w or h != orig_h:
#         print(f"📐 Ajustando resolución: {orig_w}x{orig_h} → {w}x{h} (múltiplo de 16)")

#     print(f"📊 Procesando {total_frames} fotogramas")
#     plot_strength_curve(total_frames, strength_start, strength_peak, strength_end, peak_at)
    
#     writer = imageio.get_writer(output_video, fps=fps)

#     ret, prev_frame = cap.read()
#     if not ret:
#         return
    
#     prev_frame_rgb = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2RGB)
#     current_strength = calculate_dynamic_strength(0, total_frames, strength_start, strength_peak, strength_end, peak_at)
    
#     prev_image = pipe(prompt, image=Image.fromarray(prev_frame_rgb), strength=current_strength).images[0]
#     frame_bgr = cv2.cvtColor(np.array(prev_image).astype(np.uint8), cv2.COLOR_RGB2BGR)
#     writer.append_data(frame_bgr)

#     frame_count = 1
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
        
#         frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         current_strength = calculate_dynamic_strength(frame_count, total_frames, 
#                                                     strength_start, strength_peak, strength_end, peak_at)
        
#         stylized = pipe(prompt, image=prev_image, strength=current_strength).images[0]
#         frame_bgr = cv2.cvtColor(np.array(stylized).astype(np.uint8), cv2.COLOR_RGB2BGR)
#         writer.append_data(frame_bgr)

#         prev_image = stylized
#         frame_count += 1
        
#         if frame_count % 10 == 0:
#             print(f"Frame {frame_count}/{total_frames} - Strength: {current_strength:.3f}")

#     cap.release()
#     writer.close()
#     print(f"✅ Video completado con strength dinámico")
#     # Iniciar monitoreo térmico
#     print("🌡️  Iniciando monitoreo térmico...")
#     thermal_manager.start_monitoring()
    
#     cap = cv2.VideoCapture(input_video)
#     fps = cap.get(cv2.CAP_PROP_FPS)
#     total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#     w, h = int(cap.get(3) * scale_factor), int(cap.get(4) * scale_factor)

#     print(f"📊 Procesando {total_frames} fotogramas a {w}x{h}")
#     writer = imageio.get_writer(output_video, fps=fps)

#     ret, prev_frame = cap.read()
#     if not ret:
#         print("❌ No se pudo leer el primer frame")
#         return
    
#     prev_frame = cv2.resize(prev_frame, (w, h))
#     prev_frame_rgb = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2RGB)

#     # Primer frame
#     print("🎬 Procesando primer fotograma...")
#     thermal_manager.wait_if_hot()  # Verificar temperatura antes de empezar
    
#     prev_image = pipe(
#         prompt, 
#         image=Image.fromarray(prev_frame_rgb), 
#         strength=strength,
#         num_inference_steps=15,  # Reducir pasos para menos calor
#         guidance_scale=7.5
#     ).images[0]

#     frame_bgr = cv2.cvtColor(np.array(prev_image).astype(np.uint8), cv2.COLOR_RGB2BGR)
#     writer.append_data(frame_bgr)
    
#     cleanup_gpu_memory()  # Limpiar después del primer frame

#     frame_count = 1
#     start_time = time.time()

#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
        
#         frame = cv2.resize(frame, (w, h))
#         frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

#         # Verificar temperatura antes de procesar
#         thermal_manager.wait_if_hot()
        
#         # Procesar frame
#         stylized = pipe(
#             prompt, 
#             image=prev_image, 
#             strength=strength,
#             num_inference_steps=15,
#             guidance_scale=7.5
#         ).images[0]
        
#         frame_bgr = cv2.cvtColor(np.array(stylized).astype(np.uint8), cv2.COLOR_RGB2BGR)
#         writer.append_data(frame_bgr)

#         prev_image = stylized
#         prev_frame_rgb = frame_rgb
#         frame_count += 1

#         # Pausa programada cada N frames para enfriar
#         if frame_count % pause_every_n_frames == 0:
#             elapsed = time.time() - start_time
#             fps_actual = frame_count / elapsed
#             eta = (total_frames - frame_count) / fps_actual / 60
            
#             print(f"\n📊 Frame {frame_count}/{total_frames} "
#                   f"({frame_count/total_frames*100:.1f}%) - "
#                   f"ETA: {eta:.1f}min - GPU: {thermal_manager.current_temp}°C")
            
#             cleanup_gpu_memory()
#             print(f"🧊 Pausa de enfriamiento ({pause_duration}s)...")
#             time.sleep(pause_duration)

#     cap.release()
#     writer.close()
#     thermal_manager.stop_monitoring()
#     cleanup_gpu_memory()
    
#     total_time = time.time() - start_time
#     print(f"✅ Video completado en {total_time/60:.1f} minutos")
#     print(f"✅ Guardado en {output_video}")

# =========================
# Función de parada de emergencia
# =========================
def emergency_stop_if_too_hot(max_temp=85):
    """Detiene todo si temperatura es crítica"""
    temp = thermal_manager.get_gpu_temperature()
    if temp and temp >= max_temp:
        print(f"🚨 TEMPERATURA CRÍTICA: {temp}°C - DETENIENDO TODO")
        cleanup_gpu_memory()
        return True
    return False

# =========================
# Ejemplo de ejecución con control térmico
# =========================
if __name__ == "__main__":
    # Verificar temperatura inicial
    initial_temp = thermal_manager.get_gpu_temperature()
    if initial_temp:
        print(f"🌡️  Temperatura inicial GPU: {initial_temp}°C")
        if initial_temp > 85:
            print("🚨 GPU muy caliente! Espera a que baje de 80°C")
            exit(1)
    
    # OPCIÓN 1: Calidad balanceada (RECOMENDADO) ⭐
    start, peak, end = apply_strength_preset("chancleteo")
    
    stylize_video_with_thermal_control(
        input_video="./inputs/usados/ballena_720.mp4",
        output_video="./caballo_biologo.mp4",
        prompt="Ernst Haeckel, detailed biological illustration, intricate, realistic, insects, birds, dogs",
        strength_start=start,
        strength_peak=peak,       
        strength_end=end,
        quality_mode="premium",   # 🏆 50 pasos (12-20 seg/frame)
        scale_factor=1.0,         # Resolución completa
        pause_every_n_frames=20,   # Pausas más frecuentes
        pause_duration=5
    )
    
    # stylize_video_with_thermal_control(
    #     input_video="./2people.mp4",
    #     output_video="./output_balanced.mp4",
    #     prompt="pop art dali-style masterpiece surrealist bizarre weird person ",
    #     strength_start=start,     # 0.2
    #     strength_peak=peak,       # 0.35  
    #     strength_end=end,         # 0.25
    #     peak_position=0.6,        # Pico al 60%
    #     quality_mode="balanced",  # 🎯 15 pasos (4-6 seg/frame)
    #     scale_factor=0.8,
    #     pause_every_n_frames=5,
    #     pause_duration=3
    # )
    
    # OPCIÓN 2: Prueba rápida (para testear)
    # start, peak, end = apply_strength_preset("sutil")
    # stylize_video_with_thermal_control(
    #     input_video="./input.mp4",
    #     output_video="./output_preview.mp4",
    #     prompt="pop art dali-style masterpiece brilliant surrealist color fish bird octopus snakes vibrant",
    #     strength_start=start,
    #     strength_peak=peak,       
    #     strength_end=end,
    #     quality_mode="preview",   # 🚀 8 pasos (2-3 seg/frame)
    #     scale_factor=0.7,         # Más pequeño para más velocidad
    # )
    
    # OPCIÓN 3: Máxima calidad (para resultado final)
    # start, peak, end = apply_strength_preset("intenso")
        # prompt="alien creature, surrealist, intricate, realistic, octane render, unreal engine, 8k",
    # stylize_video_with_thermal_control(
    #     input_video="./ballena_480.mp4",
    #     output_video="./yubarta_premium.mp4",
    #     prompt="A majestic whale leaping out of the ocean, surrounded by fantastical marine creatures, illustrated in the style of Ernst Haeckel, intricate details, scientific illustration with ornamental symmetry, vibrant ocean tones, surreal atmosphere, bioluminescent patterns in the water, elegant natural forms",
    #     strength_start=start,
    #     strength_peak=peak,       
    #     strength_end=end,
    #     quality_mode="premium",   # 🏆 50 pasos (12-20 seg/frame)
    #     scale_factor=1.0,         # Resolución completa
    #     pause_every_n_frames=5,   # Pausas más frecuentes
    #     pause_duration=5
    # )