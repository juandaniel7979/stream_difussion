"""
utils/strength_control.py
Control dinámico de strength para procesamiento de video con Stable Diffusion
"""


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
    
    # Mostrar algunos puntos clave
    key_points = [0, int(total_frames * 0.25), int(total_frames * peak_position), 
                  int(total_frames * 0.75), total_frames - 1]
    
    for point in key_points:
        if point < total_frames:
            s = strengths[point]
            progress = point / (total_frames - 1) * 100
            status = "🔥" if s >= 0.4 else "🟡" if s >= 0.25 else "🟢"
            print(f"   Frame {point:3d} ({progress:3.0f}%): strength = {s:.3f} {status}")
    
    print(f"   📊 Rango real aplicado: {min(strengths):.3f} - {max(strengths):.3f}")
    return strengths


# Presets recomendados para diferentes efectos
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
    "construccion": {
        "start": 0.15, "peak": 0.4, "end": 0.2,
        "description": "Construcción dramática con final sutil"
    }
}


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
        return 0.2, 0.35, 0.25  # Default moderado