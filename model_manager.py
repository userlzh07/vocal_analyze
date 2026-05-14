"""
模型管理：懒加载 + 显存管理
使用 torchcrepe（纯PyTorch，无需编译）
"""
import torch
import os
from config import MODELS_DIR, DEVICE

class ModelManager:
    _instance = None
    _models = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def get_demucs(self):
        """人声分离模型"""
        if 'demucs' not in self._models:
            print("Loading Demucs...")
            from demucs.pretrained import get_model
            os.environ['TORCH_HOME'] = str(MODELS_DIR)
            
            model = get_model("htdemucs_ft")
            self._models['demucs'] = model.to(DEVICE).eval()
            
            for p in model.parameters():
                p.requires_grad = False
            print("Demucs ready")
        return self._models['demucs']
    
    def get_crepe(self):
        """音高检测模型（torchcrepe版）"""
        if 'crepe' not in self._models:
            print("Loading torchcrepe...")
            import torchcrepe
            self._models['crepe'] = torchcrepe
            print("torchcrepe ready")
        return self._models['crepe']
    
    def unload_all(self):
        """清理显存"""
        self._models.clear()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        print("GPU memory cleared")

models = ModelManager()
