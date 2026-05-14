"""
配置中心：所有路径指向 F:/vocal/，硬件适配 RTX 4060 8GB
"""
from pathlib import Path
import os

# === F盘根目录 ===
ROOT = Path("F:/vocal")
ROOT.mkdir(exist_ok=True)

# 子目录
MODELS_DIR = ROOT / "models"
INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"
TEMP_DIR = ROOT / "temp"
RECORDINGS_DIR = ROOT / "recordings"
TIMBRE_DB = MODELS_DIR / "timbre_database.json"

# 创建目录
for d in [MODELS_DIR, INPUT_DIR, OUTPUT_DIR, TEMP_DIR, RECORDINGS_DIR]:
    d.mkdir(exist_ok=True)

# 环境变量（强制模型存F盘）
os.environ['TORCH_HOME'] = str(MODELS_DIR)
os.environ['XDG_CACHE_HOME'] = str(MODELS_DIR)
os.environ['HF_HOME'] = str(MODELS_DIR / "huggingface")

# === 硬件配置 ===
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DEVICE_NAME = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"

if DEVICE == "cuda":
    torch.backends.cudnn.benchmark = True
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"GPU: {DEVICE_NAME} | {vram:.1f}GB VRAM")

# === 音频参数 ===
SAMPLE_RATE = 44100
CREPE_SR = 16000
CHUNK_DURATION = 5
BUFFER_SECONDS = 30
N_FFT = 2048
HOP_LENGTH = 512
N_MFCC = 13

# RTX 4060 8GB 优化
SEGMENT_SECONDS = 15
OVERLAP_RATIO = 0.5

print(f"Work dir: {ROOT}")
print(f"Device: {DEVICE_NAME}")
