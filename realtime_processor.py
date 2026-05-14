"""
实时麦克风：录音 + 实时音高检测 + 完整分析
修复：线程安全（Queue替代deque）、torchcrepe导入保护
"""
import numpy as np
import sounddevice as sd
import librosa
import torch
import torchaudio
import soundfile as sf
import json
import queue  # 线程安全队列
from pathlib import Path
import threading
import time
from config import SAMPLE_RATE, CREPE_SR, CHUNK_DURATION, RECORDINGS_DIR, DEVICE
from model_manager import models
from timbre_analyzer import timbre_analyzer

class RealtimeProcessor:
    def __init__(self):
        self.sr = SAMPLE_RATE
        self.chunk_samples = int(CHUNK_DURATION * self.sr)
        
        # 使用线程安全的 Queue 替代 deque
        self.audio_buffer = queue.Queue(maxsize=30 * self.sr)
        self.is_recording = False
        self.stream = None
        
        self.pitch_history = []
        self.recording_data = []
        self.start_time = None
        self._lock = threading.Lock()  # 保护共享状态
        
    def start_recording(self, duration=None):
        """开始录音"""
        with self._lock:
            self.is_recording = True
            self.recording_data = []
            self.start_time = time.time()
            self.pitch_history = []
            # 清空队列
            while not self.audio_buffer.empty():
                try:
                    self.audio_buffer.get_nowait()
                except queue.Empty:
                    break
        
        def callback(indata, frames, time_info, status):
            if status:
                print(f"Audio status: {status}")
            
            audio = indata[:, 0] if indata.ndim > 1 else indata.flatten()
            
            # 线程安全：放入队列
            try:
                for sample in audio:
                    self.audio_buffer.put_nowait(sample)
            except queue.Full:
                # 队列满，丢弃旧数据
                try:
                    self.audio_buffer.get_nowait()
                    self.audio_buffer.put_nowait(sample)
                except queue.Empty:
                    pass
            
            # 复制到录音数据（需要锁保护）
            with self._lock:
                if self.is_recording:
                    self.recording_data.extend(audio.tolist())
            
            # 实时分析（轻量版）
            self._realtime_analyze(audio)
        
        self.stream = sd.InputStream(
            samplerate=self.sr,
            channels=1,
            dtype=np.float32,
            blocksize=self.chunk_samples,
            callback=callback
        )
        
        self.stream.start()
        print(f"Recording started... {self.sr}Hz")
        
        if duration:
            threading.Timer(duration, self.stop_recording).start()
        
        return True
    
    def stop_recording(self, save_name=None):
        """停止并分析"""
        with self._lock:
            if not self.is_recording:
                return None
            self.is_recording = False
        
        self.stream.stop()
        self.stream.close()
        
        # 收集剩余数据
        remaining_data = []
        while not self.audio_buffer.empty():
            try:
                remaining_data.append(self.audio_buffer.get_nowait())
            except queue.Empty:
                break
        
        with self._lock:
            final_data = np.array(self.recording_data + remaining_data)
        
        if save_name:
            save_path = RECORDINGS_DIR / f"{save_name}.wav"
            sf.write(save_path, final_data, self.sr)
            print(f"Saved: {save_path}")
            return self._analyze_full(save_path)
        
        return final_data
    
    def _realtime_analyze(self, chunk):
        """实时音高（轻量版 - librosa pyin）"""
        if len(chunk) < 1024:
            return
        
        try:
            # 降采样到 16kHz 以加速
            chunk_16k = librosa.resample(chunk, orig_sr=self.sr, target_sr=CREPE_SR)
            f0, voiced, _ = librosa.pyin(chunk_16k, fmin=65, fmax=600, sr=CREPE_SR)  # 修复：调整音高范围
            
            if f0 is not None and np.any(voiced):
                valid = f0[voiced]
                if len(valid) > 0:
                    with self._lock:
                        self.pitch_history.append({
                            'time': time.time() - self.start_time,
                            'freq': float(np.mean(valid)),
                            'note': self._freq_to_note(np.mean(valid))
                        })
                        # 限制历史长度
                        if len(self.pitch_history) > 100:
                            self.pitch_history.pop(0)
        except Exception as e:
            # 实时分析失败不中断录音
            pass
    
    def _analyze_full(self, wav_path):
        """完整分析（torchcrepe）"""
        print("Analyzing...")
        y, sr = librosa.load(wav_path, sr=SAMPLE_RATE)
        
        pitch_result = None
        try:
            import torchcrepe
            
            audio_torch = torch.from_numpy(y).float().unsqueeze(0)
            if sr != torchcrepe.SAMPLE_RATE:
                resampler = torchaudio.transforms.Resample(sr, torchcrepe.SAMPLE_RATE)
                audio_torch = resampler(audio_torch)
            
            audio_torch = audio_torch.to(DEVICE)
            
            with torch.no_grad():
                pitch, conf = torchcrepe.predict(
                    audio_torch, torchcrepe.SAMPLE_RATE,
                    hop_length=160, fmin=65, fmax=600,  # 修复：调整音高范围
                    model='full', device=DEVICE
                )
            
            pitch_np = pitch.squeeze().cpu().numpy()
            conf_np = conf.squeeze().cpu().numpy()
            
            voiced = conf_np > 0.5
            pitch_result = {
                'mean': float(np.mean(pitch_np[voiced])) if np.any(voiced) else 0,
                'min': float(np.min(pitch_np[voiced])) if np.any(voiced) else 0,
                'max': float(np.max(pitch_np[voiced])) if np.any(voiced) else 0,
                'stability': float(100 - np.std(pitch_np[voiced])/10) if np.any(voiced) else 0
            }
        except Exception as e:
            print(f"Pitch analysis failed: {e}")
            pitch_result = {'error': str(e)}
        
        timbre = timbre_analyzer.extract(y, sr=sr)
        
        report = {
            'file': str(wav_path),
            'duration': len(y) / sr,
            'pitch': pitch_result,
            'timbre': timbre
        }
        
        with open(Path(wav_path).with_suffix('.json'), 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        return report
    
    def _freq_to_note(self, freq):
        """频率转音符"""
        if freq <= 0:
            return "N/A"
        n = round(69 + 12 * np.log2(freq / 440.0))
        notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        return notes[n % 12] + str(n // 12 - 1)
    
    def get_current_pitch(self):
        """线程安全获取当前音高"""
        with self._lock:
            if len(self.pitch_history) == 0:
                return None
            return self.pitch_history[-1]

realtime = RealtimeProcessor()
