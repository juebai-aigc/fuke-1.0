"""硬件能力检测与设备画像。

检测 GPU、内存、CPU，输出设备能力等级，供模型选择使用。
"""
import os
import platform
import subprocess
from pathlib import Path


def detect_gpu():
    """检测 GPU 类型和显存。

    返回: {'type': 'nvidia'|'amd'|'intel'|None, 'vram_gb': float, 'name': str}
    """
    gpu = {'type': None, 'vram_gb': 0.0, 'name': 'none'}

    # NVIDIA GPU
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0 and result.stdout.strip():
            line = result.stdout.strip().split('\n')[0]
            parts = [p.strip() for p in line.split(',')]
            if len(parts) >= 2:
                gpu['type'] = 'nvidia'
                gpu['name'] = parts[0]
                gpu['vram_gb'] = float(parts[1]) / 1024  # MB -> GB
                return gpu
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass

    # AMD GPU (Linux)
    try:
        result = subprocess.run(
            ['rocm-smi', '--showproductname', '--showmeminfo', 'vram'],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            gpu['type'] = 'amd'
            gpu['name'] = 'AMD GPU'
            # 解析显存，简化处理
            for line in result.stdout.split('\n'):
                if 'VRAM Total' in line:
                    try:
                        gpu['vram_gb'] = float(line.split()[-2]) / 1024
                    except (ValueError, IndexError):
                        pass
                    break
            return gpu
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Intel GPU (Windows)
    if platform.system() == 'Windows':
        try:
            result = subprocess.run(
                ['wmic', 'path', 'win32_VideoController', 'get', 'name,AdapterRAM'],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0 and 'Intel' in result.stdout:
                gpu['type'] = 'intel'
                gpu['name'] = 'Intel GPU'
                # Intel 核显通常共享内存，估算为系统内存的一半
                gpu['vram_gb'] = get_ram_gb() * 0.5
                return gpu
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

    return gpu


def get_ram_gb():
    """获取系统总内存（GB）。"""
    try:
        if platform.system() == 'Windows':
            import ctypes
            kernel32 = ctypes.windll.kernel32
            c_ulonglong = ctypes.c_ulonglong
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ('dwLength', ctypes.c_ulong),
                    ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', c_ulonglong),
                    ('ullAvailPhys', c_ulonglong),
                    ('ullTotalPageFile', c_ulonglong),
                    ('ullAvailPageFile', c_ulonglong),
                    ('ullTotalVirtual', c_ulonglong),
                    ('ullAvailVirtual', c_ulonglong),
                    ('ullAvailExtendedVirtual', c_ulonglong),
                ]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(stat)
            kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return stat.ullTotalPhys / (1024**3)
        else:
            # Linux
            with open('/proc/meminfo') as f:
                for line in f:
                    if line.startswith('MemTotal:'):
                        kb = int(line.split()[1])
                        return kb / (1024**2)
    except Exception:
        pass
    return 4.0  # 默认 4GB


def get_cpu_cores():
    """获取 CPU 核心数。"""
    return os.cpu_count() or 1


def get_device_tier(device):
    """根据设备能力返回等级：low / medium / high / extreme。

    评级标准：
    - low: 无 GPU, RAM < 8GB
    - medium: 无 GPU, RAM >= 8GB 或 有 GPU, VRAM < 6GB
    - high: 有 GPU, VRAM >= 6GB 或 RAM >= 16GB
    - extreme: 有 GPU, VRAM >= 12GB 或 RAM >= 32GB
    """
    gpu = device['gpu']
    ram = device['ram_gb']
    vram = gpu.get('vram_gb', 0)

    if gpu['type'] is None and ram < 8:
        return 'low'
    if gpu['type'] is None and ram >= 8:
        return 'medium'
    if gpu['type'] is not None and vram < 6:
        return 'medium'
    if gpu['type'] is not None and vram >= 6:
        return 'high'
    if gpu['type'] is not None and vram >= 12:
        return 'extreme'
    return 'medium'


def detect_device():
    """检测当前设备能力，返回完整画像。

    返回:
        {
            'gpu': {'type': ..., 'vram_gb': ..., 'name': ...},
            'ram_gb': float,
            'cpu_cores': int,
            'tier': 'low'|'medium'|'high'|'extreme',
            'platform': str,
        }
    """
    gpu = detect_gpu()
    ram = get_ram_gb()
    cores = get_cpu_cores()

    device = {
        'gpu': gpu,
        'ram_gb': ram,
        'cpu_cores': cores,
        'platform': platform.system(),
    }
    device['tier'] = get_device_tier(device)
    return device


if __name__ == '__main__':
    import json
    print(json.dumps(detect_device(), indent=2, ensure_ascii=False))
