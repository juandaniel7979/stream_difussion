#!/usr/bin/env python3
"""
Diagnóstico completo para RTX 2070 con Stable Diffusion
Ejecuta este script primero para verificar que todo esté correctamente instalado
"""

import sys
print("🔍 Iniciando diagnóstico del sistema...")

# 1. Verificar Python
print(f"🐍 Python: {sys.version}")
if sys.version_info < (3, 8):
    print("❌ Python 3.8+ requerido")
    sys.exit(1)

# 2. Verificar PyTorch
try:
    import torch
    print(f"🔥 PyTorch: {torch.__version__}")
    print(f"🚀 CUDA disponible: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"📱 GPU: {torch.cuda.get_device_name(0)}")
        print(f"💾 VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        print(f"🔢 Versión CUDA: {torch.version.cuda}")
    else:
        print("❌ CUDA no disponible")
        sys.exit(1)
except ImportError:
    print("❌ PyTorch no instalado")
    sys.exit(1)

# 3. Verificar xFormers
try:
    import xformers
    print(f"⚡ xFormers: {xformers.__version__}")
except ImportError:
    print("⚠️  xFormers no instalado (ALTAMENTE RECOMENDADO para RTX 2070)")
    print("   Instalar con: pip install xformers")

# 4. Verificar Diffusers
try:
    import diffusers
    print(f"🎨 Diffusers: {diffusers.__version__}")
except ImportError:
    print("❌ Diffusers no instalado")
    sys.exit(1)

# 5. Verificar otras dependencias
dependencias = {
    'cv2': 'opencv-python',
    'numpy': 'numpy',
    'PIL': 'Pillow',
    'transformers': 'transformers',
    'accelerate': 'accelerate'
}

for modulo, paquete in dependencias.items():
    try:
        if modulo == 'cv2':
            import cv2
            print(f"📷 OpenCV: {cv2.__version__}")
        elif modulo == 'PIL':
            from PIL import Image
            print("🖼️  Pillow: OK")
        else:
            exec(f"import {modulo}")
            print(f"✅ {modulo}: OK")
    except ImportError:
        print(f"❌ {modulo} no instalado - pip install {paquete}")

# 6. Verificar monitoreo GPU
try:
    import pynvml
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    print(f"🌡️  Temperatura GPU actual: {temp}°C")
except:
    print("⚠️  pynvml no disponible, usando método alternativo")

# 7. Test de memoria
print("\n🧪 Ejecutando tests de memoria...")
try:
    # Test básico de VRAM
    x = torch.randn(100, 100).cuda()
    print(f"✅ Test básico CUDA: OK")
    
    # Test de memoria disponible
    torch.cuda.empty_cache()
    memoria_libre = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()
    print(f"💾 Memoria libre: {memoria_libre / 1024**3:.2f} GB")
    
    if memoria_libre < 2 * 1024**3:  # Menos de 2GB libre
        print("⚠️  Poca memoria disponible, considera cerrar otras aplicaciones")
    
    del x
    torch.cuda.empty_cache()
    
except Exception as e:
    print(f"❌ Error en test de memoria: {e}")

# 8. Test de Stable Diffusion básico
print("\n🎨 Test de Stable Diffusion...")
try:
    from diffusers import StableDiffusionImg2ImgPipeline
    from PIL import Image
    import numpy as np
    
    # Crear imagen de prueba pequeña
    test_image = Image.fromarray(np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8))
    
    print("📥 Descargando/cargando modelo (puede tardar la primera vez)...")
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False
    ).to("cuda")
    
    # Aplicar optimizaciones
    pipe.enable_attention_slicing("max")
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("✅ xFormers activado")
    except:
        print("⚠️  xFormers no disponible")
    
    pipe.enable_model_cpu_offload()
    
    print("🎨 Generando imagen de prueba...")
    with torch.inference_mode():
        result = pipe(
            "test painting",
            image=test_image,
            strength=0.1,
            guidance_scale=5.0,
            num_inference_steps=5
        ).images[0]
    
    print("✅ Test de Stable Diffusion: EXITOSO")
    memoria_usada = torch.cuda.max_memory_allocated() / 1024**3
    print(f"💾 VRAM máxima usada en test: {memoria_usada:.2f} GB")
    
    # Limpiar
    del pipe, result, test_image
    torch.cuda.empty_cache()
    
except Exception as e:
    print(f"❌ Test de Stable Diffusion falló: {e}")
    print("   Esto puede indicar problemas con la instalación")

# 9. Recomendaciones específicas para RTX 2070
print("\n🎯 RECOMENDACIONES PARA RTX 2070:")
print("✅ Usar skip_frames=2 (procesar 1 de cada 2 frames)")
print("✅ Usar resize_factor=0.75 (procesar al 75% de resolución)")
print("✅ Usar steps=12 (balance velocidad/calidad)")
print("✅ Mantener temperatura <80°C")
print("✅ Instalar xFormers si no está instalado")

# 10. Comandos de instalación recomendados
print("\n📦 COMANDOS DE INSTALACIÓN RECOMENDADOS:")
print("pip install torch==2.1.0+cu121 torchvision==0.16.0+cu121 --index-url https://download.pytorch.org/whl/cu121")
print("pip install xformers==0.0.22.post7")  
print("pip install diffusers==0.24.0 accelerate transformers")
print("pip install opencv-python pynvml psutil")

print("\n🎉 Diagnóstico completado!")