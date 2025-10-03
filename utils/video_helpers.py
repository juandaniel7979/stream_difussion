"""
utils/video_helpers.py
Funciones auxiliares para procesamiento de video
"""

import numpy as np
import torch
from PIL import Image


def to_tensor(pic):
    """
    Convierte imagen PIL o numpy array a tensor PyTorch
    
    Args:
        pic: Imagen PIL o numpy array
        
    Returns:
        torch.Tensor: Tensor normalizado (C, H, W) en rango [0, 1]
    """
    arr = np.array(pic) if not isinstance(pic, np.ndarray) else pic
    arr = arr.astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def to_pil(tensor):
    """
    Convierte tensor PyTorch a imagen PIL
    
    Args:
        tensor: Tensor PyTorch (C, H, W) en rango [0, 1]
        
    Returns:
        PIL.Image: Imagen PIL
    """
    arr = tensor.detach().cpu().permute(1, 2, 0).numpy()
    arr = np.clip(arr * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def make_divisible_by_16(dimension):
    """
    Redondea una dimensión al múltiplo de 16 más cercano
    Requerido para compatibilidad con codecs de video
    
    Args:
        dimension: Dimensión original (ancho o alto)
        
    Returns:
        int: Dimensión ajustada a múltiplo de 16
    """
    return int(np.ceil(dimension / 16) * 16)


def cleanup_gpu_memory(device):
    """
    Limpia memoria GPU
    
    Args:
        device: torch.device - dispositivo a limpiar
    """
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def get_quality_settings(quality_mode="balanced"):
    """
    Obtiene configuración de calidad para procesamiento
    
    Args:
        quality_mode: Modo de calidad ("preview", "balanced", "quality", "premium")
        
    Returns:
        dict: Configuración con steps y tiempo estimado
    """
    settings = {
        "preview": {
            "steps": 8,
            "time_per_frame": "2-3 seg",
            "description": "Solo para pruebas rápidas"
        },
        "balanced": {
            "steps": 15,
            "time_per_frame": "4-6 seg",
            "description": "Balance recomendado ⭐"
        },
        "quality": {
            "steps": 25,
            "time_per_frame": "7-10 seg",
            "description": "Alta calidad"
        },
        "premium": {
            "steps": 50,
            "time_per_frame": "12-20 seg",
            "description": "Máxima calidad"
        }
    }
    
    return settings.get(quality_mode, settings["balanced"])


def calculate_video_stats(cap, scale_factor=1.0):
    """
    Calcula estadísticas del video de entrada
    
    Args:
        cap: cv2.VideoCapture object
        scale_factor: Factor de escalado (0.0-1.0)
        
    Returns:
        dict: Diccionario con estadísticas del video
    """
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w = int(cap.get(3))
    orig_h = int(cap.get(4))
    
    # Aplicar scale_factor
    scaled_w = int(orig_w * scale_factor)
    scaled_h = int(orig_h * scale_factor)
    
    # Ajustar a múltiplos de 16
    w = make_divisible_by_16(scaled_w)
    h = make_divisible_by_16(scaled_h)
    
    return {
        'fps': fps,
        'total_frames': total_frames,
        'orig_width': orig_w,
        'orig_height': orig_h,
        'process_width': w,
        'process_height': h,
        'dimension_adjusted': w != scaled_w or h != scaled_h
    }


def print_video_info(stats, quality_settings):
    """
    Imprime información del video a procesar
    
    Args:
        stats: Diccionario con estadísticas del video
        quality_settings: Configuración de calidad
    """
    print(f"📊 Resolución original: {stats['orig_width']}x{stats['orig_height']}")
    print(f"📊 Resolución de procesamiento: {stats['process_width']}x{stats['process_height']}")
    
    if stats['dimension_adjusted']:
        print(f"📐 Dimensiones ajustadas a múltiplos de 16 para compatibilidad")
    
    print(f"📊 Procesando {stats['total_frames']} fotogramas a {stats['fps']:.1f} FPS")
    print(f"🎨 Modo de calidad: {quality_settings['description']}")
    print(f"🔧 Pasos de inferencia: {quality_settings['steps']}")
    print(f"⏱️  Tiempo estimado por frame: {quality_settings['time_per_frame']}")