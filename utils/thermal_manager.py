"""
utils/thermal_manager.py
Gestión térmica de GPU para procesamiento de video con IA
"""

import subprocess
import time
import threading


class GPUThermalManager:
    """Monitorea y controla la temperatura de la GPU durante el procesamiento"""
    
    def __init__(self, max_temp=82, check_interval=10, cool_down_time=30):
        """
        Args:
            max_temp: Temperatura máxima permitida en °C
            check_interval: Intervalo de verificación en segundos
            cool_down_time: Tiempo de espera durante enfriamiento en segundos
        """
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


def emergency_stop_if_too_hot(thermal_manager, max_temp=85):
    """
    Detiene todo si temperatura es crítica
    
    Args:
        thermal_manager: Instancia de GPUThermalManager
        max_temp: Temperatura crítica en °C
        
    Returns:
        bool: True si se debe detener, False si es seguro continuar
    """
    temp = thermal_manager.get_gpu_temperature()
    if temp and temp >= max_temp:
        print(f"🚨 TEMPERATURA CRÍTICA: {temp}°C - DETENIENDO TODO")
        return True
    return False