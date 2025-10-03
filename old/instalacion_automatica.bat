#!/bin/bash
# Script de instalación completa para RTX 2070 con Python 3.11 + CUDA 12.1

echo "🚀 Instalación completa para RTX 2070..."

# Verificar que estemos en el entorno correcto
if [[ "$CONDA_DEFAULT_ENV" == "streamdiff_v1" ]]; then
    echo "✅ Entorno streamdiff_v1 activo"
else
    echo "⚠️  Activando entorno streamdiff_v1..."
    source activate streamdiff_v1
fi

# Limpiar instalaciones previas problemáticas
echo "🧹 Limpiando instalaciones previas..."
pip cache purge
pip uninstall torch torchvision torchaudio -y
pip uninstall diffusers transformers accelerate -y
pip uninstall huggingface_hub -y

# 1. PyTorch con CUDA 12.1 (compatible con RTX 2070)
echo "🔥 Instalando PyTorch con CUDA 12.1..."
pip install torch==2.1.0+cu121 torchvision==0.16.0+cu121 torchaudio==2.1.0+cu121 --index-url https://download.pytorch.org/whl/cu121

# 2. HuggingFace Hub (versión compatible)
echo "🤗 Instalando HuggingFace Hub..."
pip install huggingface_hub==0.17.3

# 3. Diffusers (versión estable compatible)
echo "🎨 Instalando Diffusers..."
pip install diffusers==0.24.0

# 4. Transformers y Accelerate
echo "🔧 Instalando dependencias de ML..."
pip install transformers==4.35.0 accelerate==0.24.0

# 5. xFormers (CRÍTICO para RTX 2070)
echo "⚡ Instalando xFormers..."
pip install xformers==0.0.22.post7

# 6. OpenCV y utilidades
echo "📷 Instalando OpenCV y utilidades..."
pip install opencv-python==4.8.1.78
pip install pillow==10.1.0
pip install numpy==1.24.3

# 7. Monitoreo de GPU
echo "🌡️  Instalando monitoreo GPU..."
pip install pynvml==11.5.0
pip install psutil==5.9.6

# 8. Dependencias adicionales
echo "📦 Instalando dependencias adicionales..."
pip install safetensors==0.4.0
pip install omegaconf==2.3.0

# 9. Verificación
echo "🔍 Verificando instalación..."
python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA disponible: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')

try:
    import xformers
    print(f'xFormers: {xformers.__version__}')
except:
    print('xFormers: NO INSTALADO')

import diffusers
print(f'Diffusers: {diffusers.__version__}')

import huggingface_hub
print(f'HuggingFace Hub: {huggingface_hub.__version__}')
"

echo "✅ Instalación completada!"
echo ""
echo "🎯 CONFIGURACIÓN RECOMENDADA PARA RTX 2070:"
echo "   - Temperatura máxima: 77°C"
echo "   - Skip frames: 2 (procesar 1 de cada 2)"
echo "   - Resize factor: 0.75"
echo "   - Steps: 12"
echo ""
echo "🧪 Ejecuta ahora: python diagnostico_rtx2070.py"