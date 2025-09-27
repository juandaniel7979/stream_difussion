import cv2
import os

def estimate_video_processing(video_path):
    """
    Estima fotogramas y tiempo de procesamiento para stylize_video
    """
    if not os.path.exists(video_path):
        print(f"❌ El archivo {video_path} no existe")
        return None
    
    # Obtener información del video
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"❌ No se pudo abrir el video {video_path}")
        return None
    
    # Propiedades del video
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps
    file_size_mb = os.path.getsize(video_path) / (1024 * 1024)
    
    cap.release()
    
    print("=" * 50)
    print("📊 INFORMACIÓN DEL VIDEO")
    print("=" * 50)
    print(f"📁 Archivo: {video_path}")
    print(f"⏱️  Duración: {duration:.2f} segundos")
    print(f"🎬 FPS: {fps:.2f}")
    print(f"🖼️  Resolución: {width}x{height}")
    print(f"📊 Total de fotogramas: {frame_count}")
    print(f"💾 Tamaño: {file_size_mb:.2f} MB")
    
    # Estimaciones de tiempo por fotograma según GPU
    # Basado en benchmarks típicos para RTX 2070 con Stable Diffusion
    print("\n" + "=" * 50)
    print("⏰ ESTIMACIÓN DE TIEMPO DE PROCESAMIENTO")
    print("=" * 50)
    
    # Tiempos estimados por fotograma (en segundos) para RTX 2070
    time_estimates = {
        "512x512 o menor": {"min": 2.5, "max": 4.0},
        "720p (1280x720)": {"min": 4.0, "max": 7.0},
        "1080p (1920x1080)": {"min": 8.0, "max": 15.0}
    }
    
    # Determinar categoría de resolución
    if max(width, height) <= 512:
        category = "512x512 o menor"
    elif max(width, height) <= 720:
        category = "720p (1280x720)"
    else:
        category = "1080p (1920x1080)"
    
    min_time_per_frame = time_estimates[category]["min"]
    max_time_per_frame = time_estimates[category]["max"]
    
    # Cálculos de tiempo total
    min_total_time = frame_count * min_time_per_frame
    max_total_time = frame_count * max_time_per_frame
    
    print(f"🎯 Categoría de resolución: {category}")
    print(f"⏱️  Tiempo por fotograma: {min_time_per_frame}-{max_time_per_frame} segundos")
    print(f"📊 Fotogramas a procesar: {frame_count}")
    
    print(f"\n🕐 TIEMPO TOTAL ESTIMADO:")
    print(f"   • Mínimo: {min_total_time/60:.1f} minutos ({min_total_time/3600:.1f} horas)")
    print(f"   • Máximo: {max_total_time/60:.1f} minutos ({max_total_time/3600:.1f} horas)")
    print(f"   • Promedio: {(min_total_time+max_total_time)/2/60:.1f} minutos")
    
    # Consideraciones adicionales
    print("\n" + "=" * 50)
    print("⚠️  CONSIDERACIONES IMPORTANTES")
    print("=" * 50)
    print("• RTX 2070 (8GB VRAM) puede manejar resoluciones hasta 720p cómodamente")
    print("• Para 1080p puede necesitar scale_factor < 1.0 para evitar OOM")
    print("• Strength más bajo (0.4-0.6) = procesamiento más rápido")
    print("• XFormers habilitado mejora velocidad ~15-20%")
    print("• El primer fotograma toma más tiempo (carga del modelo)")
    print("• Temperaturas altas pueden causar throttling y ralentizar")
    
    # Recomendaciones específicas
    print(f"\n💡 RECOMENDACIONES PARA TU VIDEO:")
    if max(width, height) > 720:
        scale_factor = 720 / max(width, height)
        print(f"• Usar scale_factor={scale_factor:.2f} para reducir resolución")
        print(f"• Esto procesaría a {int(width*scale_factor)}x{int(height*scale_factor)}")
    
    if file_size_mb > 10:
        print("• Considera comprimir el video de entrada para acelerar I/O")
    
    print(f"• Recomendado: strength=0.5-0.6 para balance velocidad/calidad")
    print(f"• Monitorear temperatura GPU durante procesamiento")
    
    return {
        'frame_count': frame_count,
        'fps': fps,
        'duration': duration,
        'resolution': f"{width}x{height}",
        'file_size_mb': file_size_mb,
        'estimated_time_range': (min_total_time, max_total_time),
        'category': category
    }

# Función para estimar basado en parámetros sin archivo
def estimate_by_params(duration_seconds, fps=30, width=1280, height=720):
    """
    Estima tiempo cuando no tienes el archivo pero conoces los parámetros
    """
    frame_count = int(duration_seconds * fps)
    
    print("=" * 50)
    print("📊 ESTIMACIÓN BASADA EN PARÁMETROS")
    print("=" * 50)
    print(f"⏱️  Duración: {duration_seconds} segundos")
    print(f"🎬 FPS estimado: {fps}")
    print(f"🖼️  Resolución estimada: {width}x{height}")
    print(f"📊 Fotogramas estimados: {frame_count}")
    
    # Misma lógica de categorización
    if max(width, height) <= 512:
        category = "512x512 o menor"
        min_time, max_time = 2.5, 4.0
    elif max(width, height) <= 720:
        category = "720p (1280x720)"
        min_time, max_time = 4.0, 7.0
    else:
        category = "1080p (1920x1080)"
        min_time, max_time = 8.0, 15.0
    
    min_total = frame_count * min_time
    max_total = frame_count * max_time
    
    print(f"\n🕐 TIEMPO TOTAL ESTIMADO:")
    print(f"   • Mínimo: {min_total/60:.1f} minutos")
    print(f"   • Máximo: {max_total/60:.1f} minutos")
    print(f"   • Promedio: {(min_total+max_total)/2/60:.1f} minutos")

# Ejemplo de uso
if __name__ == "__main__":
    # Opción 1: Si tienes el archivo
    video_path = "./input.mp4"  # Cambia por tu ruta
    
    if os.path.exists(video_path):
        results = estimate_video_processing(video_path)
    else:
        print("📋 Archivo no encontrado, usando estimación por parámetros...")
        # Opción 2: Estimación para tu video de 9 segundos
        print("Para tu video de 9 segundos, 1.8MB:")
        estimate_by_params(duration_seconds=9, fps=30, width=1280, height=720)