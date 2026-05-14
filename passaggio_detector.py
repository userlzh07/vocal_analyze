"""
换声点(Passaggio)检测模块 - Phase 1/2/3 完整实现
基于音高分bin的多特征融合检测 + 基频同步分析

核心改进：
1. 按音高分bin聚合 - 平滑颤音波动
2. 多特征检测 - MFCC 1/7-12 + 频谱质心 + 频谱斜率 + HNR/Jitter/Shimmer
3. 声乐约束过滤 - 基于生理换声区理论范围
4. 多歌交叉验证 - 区分生理换声点和技术换声点
5. 基频同步分析 - 波形对称性、GCI检测、气息声分析
"""

import numpy as np
import librosa
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from enum import Enum
from scipy.stats import skew
from scipy.signal import find_peaks, correlate


class VoiceGender(Enum):
    """声部性别"""
    MALE = "male"
    FEMALE = "female"
    UNKNOWN = "unknown"


class PassaggioType(Enum):
    """换声点类型"""
    FIRST = "first"      # 第一换声点：胸声→混声
    SECOND = "second"    # 第二换声点：混声→头声
    UNKNOWN = "unknown"


@dataclass
class PitchBin:
    """音高bin数据结构"""
    center_freq: float          # bin中心频率(Hz)
    center_midi: int            # bin中心MIDI音符
    note_name: str              # 音名(e.g., "A3")
    frames: List[int]           # 包含的帧索引
    features: Dict[str, float]  # 聚合特征
    valid: bool                 # 是否有效（帧数足够）


@dataclass
class TransitionCandidate:
    """换声点候选"""
    pitch_hz: float
    pitch_note: str
    midi_note: int
    confidence: float
    features_changed: List[str]
    passaggio_type: PassaggioType
    is_in_theoretical_range: bool


class PitchBinAggregator:
    """
    音高分bin聚合器
    将音频按音高（而非时间）分bin，平滑颤音/滑音波动
    """
    
    def __init__(self, bin_size_semitones: float = 1.0, min_frames_per_bin: int = 10):
        """
        Args:
            bin_size_semitones: bin大小（半音），默认1个半音
            min_frames_per_bin: 每个bin最少帧数才视为有效
        """
        self.bin_size = bin_size_semitones
        self.min_frames = min_frames_per_bin
        
    def aggregate(self, y: np.ndarray, sr: int, 
                  pitch_data: Dict) -> List[PitchBin]:
        """
        将音频数据按音高分bin聚合
        
        Returns:
            List[PitchBin]: 按音高排序的bin列表（从低到高）
        """
        f0 = np.array(pitch_data['freq'])
        times = np.array(pitch_data['times'])
        
        # 只取有效音高
        valid_mask = (f0 > 60) & (f0 < 1000) & (~np.isnan(f0))
        f0_valid = f0[valid_mask]
        times_valid = times[valid_mask]
        indices = np.where(valid_mask)[0]
        
        if len(f0_valid) < 50:
            return []
        
        # 转换为MIDI note number (69 = A4 = 440Hz)
        midi_notes = 69 + 12 * np.log2(f0_valid / 440.0)
        
        # 按bin大小分组（以bin中心为键）
        bin_groups = {}
        for i, midi in enumerate(midi_notes):
            # 计算bin中心（半音的整数倍）
            bin_center = round(midi / self.bin_size) * self.bin_size
            if bin_center not in bin_groups:
                bin_groups[bin_center] = []
            bin_groups[bin_center].append(indices[i])
        
        # 创建PitchBin对象
        bins = []
        for midi_center in sorted(bin_groups.keys()):
            frames = bin_groups[midi_center]
            if len(frames) < self.min_frames:
                continue
                
            # 计算该bin的实际平均频率
            avg_freq = np.mean(f0_valid[np.isin(indices, frames)])
            note_name = self._midi_to_note(midi_center)
            
            bins.append(PitchBin(
                center_freq=avg_freq,
                center_midi=int(midi_center),
                note_name=note_name,
                frames=frames,
                features={},  # 稍后填充
                valid=True
            ))
        
        return bins
    
    def _midi_to_note(self, midi: float) -> str:
        """MIDI note number转音名"""
        notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        midi_rounded = round(midi)
        octave = (midi_rounded // 12) - 1
        note = notes[midi_rounded % 12]
        return f"{note}{octave}"


class FeatureExtractor:
    """
    多特征提取器
    提取用于换声点检测的6维特征
    """
    
    def __init__(self, sr: int = 22050):
        self.sr = sr
        self.n_fft = 2048
        self.hop_length = 512
        
    def extract_for_bins(self, y: np.ndarray, 
                         bins: List[PitchBin],
                         pitch_data: Dict) -> List[PitchBin]:
        """
        为每个音高bin提取聚合特征
        
        特征向量：
        1. MFCC 1均值（低频能量）
        2. MFCC 1标准差（稳定性）
        3. MFCC 7-12均值（高频泛音）
        4. 频谱质心（亮度）
        5. 频谱斜率（高频衰减）
        6. HNR近似值（谐波噪声比）
        """
        # 计算完整的MFCC和频谱特征
        mfccs = librosa.feature.mfcc(
            y=y, sr=self.sr, n_mfcc=13, 
            n_fft=self.n_fft, hop_length=self.hop_length
        )
        
        centroids = librosa.feature.spectral_centroid(
            y=y, sr=self.sr, n_fft=self.n_fft, hop_length=self.hop_length
        )[0]
        
        # 频谱斜率（高频衰减率）
        spec = np.abs(librosa.stft(y, n_fft=self.n_fft, hop_length=self.hop_length))
        freqs = librosa.fft_frequencies(sr=self.sr, n_fft=self.n_fft)
        
        # 计算HNR近似（谐波/噪声比）
        harmonic = librosa.effects.harmonic(y)
        percussive = librosa.effects.percussive(y)
        
        # 将时间轴对齐到特征帧
        times = np.array(pitch_data['times'])
        f0 = np.array(pitch_data['freq'])  # 用于Jitter计算
        frame_times = librosa.frames_to_time(
            range(mfccs.shape[1]), sr=self.sr, hop_length=self.hop_length
        )
        
        for bin_obj in bins:
            # 找到该bin对应的时间帧
            bin_times = times[bin_obj.frames]
            feature_frames = []
            
            for t in bin_times:
                idx = np.argmin(np.abs(frame_times - t))
                if idx < mfccs.shape[1]:
                    feature_frames.append(idx)
            
            if not feature_frames:
                bin_obj.valid = False
                continue
            
            # 提取各特征
            mfcc_1_values = mfccs[0, feature_frames]
            mfcc_high_values = mfccs[6:12, feature_frames]  # MFCC 7-12
            centroid_values = centroids[feature_frames]
            
            # 计算频谱斜率（使用第1帧作为代表）
            if feature_frames:
                frame_idx = feature_frames[len(feature_frames)//2]
                if frame_idx < spec.shape[1]:
                    spec_frame = spec[:, frame_idx]
                    # 线性拟合log频谱 vs log频率
                    log_freqs = np.log(freqs[1:] + 1e-10)  # 跳过DC
                    log_spec = np.log(spec_frame[1:] + 1e-10)
                    slope = np.polyfit(log_freqs[:100], log_spec[:100], 1)[0]
                else:
                    slope = 0
            else:
                slope = 0
            
            # HNR近似：谐波能量 / 总能量
            harmonic_frames = harmonic[::self.hop_length][:len(feature_frames)]
            if len(harmonic_frames) > 0:
                hnr_approx = np.mean(harmonic_frames**2) / (np.mean(y[::self.hop_length][:len(feature_frames)]**2) + 1e-10)
            else:
                hnr_approx = 0.5
            
            # === Phase 2: 高级声学特征 ===
            
            # 1. 精确的HNR (Harmonics-to-Noise Ratio)
            hnr_detailed = self._calculate_hnr(y, bin_times, self.sr)
            
            # 2. Jitter (基频微扰) - 频率稳定性
            jitter = self._calculate_jitter(f0, bin_obj.frames)
            
            # 3. Shimmer (振幅微扰) - 振幅稳定性  
            shimmer = self._calculate_shimmer(y, bin_times, self.sr)
            
            # 4. Singer's Formant (2.5-4kHz) 能量分析
            singers_formant = self._calculate_singers_formant(spec, feature_frames, freqs)
            
            # 5. 谐波衰减率 (1st到5th泛音)
            harmonic_tilt = self._calculate_harmonic_tilt(y, bin_obj.center_freq, bin_times, self.sr)
            
            bin_obj.features = {
                # Phase 1 基础特征
                'mfcc_1_mean': float(np.mean(mfcc_1_values)),
                'mfcc_1_std': float(np.std(mfcc_1_values)),
                'mfcc_7_12_mean': float(np.mean(mfcc_high_values)),
                'centroid_mean': float(np.mean(centroid_values)),
                'spectral_slope': float(slope),
                'hnr_approx': float(hnr_approx),
                'frame_count': len(feature_frames),
                
                # Phase 2 高级特征
                'hnr_detailed': float(hnr_detailed),
                'jitter_percent': float(jitter),
                'shimmer_percent': float(shimmer),
                'singers_formant_db': float(singers_formant),
                'harmonic_tilt': float(harmonic_tilt)
            }
        
        # 过滤无效bin
        return [b for b in bins if b.valid]
    
    def _calculate_hnr(self, y: np.ndarray, bin_times: np.ndarray, sr: int) -> float:
        """
        精确计算HNR (Harmonics-to-Noise Ratio)
        使用自相关方法估计周期性和非周期性成分
        """
        try:
            # 提取对应时间段的音频
            start_sample = int(bin_times[0] * sr) if len(bin_times) > 0 else 0
            end_sample = int(bin_times[-1] * sr) if len(bin_times) > 0 else len(y)
            start_sample = max(0, start_sample)
            end_sample = min(len(y), end_sample)
            
            if end_sample - start_sample < sr * 0.1:  # 至少100ms
                return 0.0
            
            segment = y[start_sample:end_sample]
            
            # 使用librosa的harmonic分离
            harmonic = librosa.effects.harmonic(segment)
            residual = segment - harmonic
            
            # 计算能量比
            harmonic_energy = np.mean(harmonic ** 2)
            noise_energy = np.mean(residual ** 2) + 1e-10
            
            # 转换为dB
            hnr_db = 10 * np.log10(harmonic_energy / noise_energy)
            
            # 限制在合理范围 (0-30dB)
            return float(np.clip(hnr_db, 0, 30))
            
        except Exception:
            return 0.0
    
    def _calculate_jitter(self, f0: np.ndarray, frame_indices: List[int]) -> float:
        """
        计算Jitter (基频微扰)
        反映相邻周期间基频的变化程度
        
        Returns:
            Jitter百分比 (典型值: 0.3%-1.5%，健康声带<1%)
        """
        try:
            # 获取该bin的有效基频值
            f0_values = f0[frame_indices]
            valid_f0 = f0_values[(~np.isnan(f0_values)) & (f0_values > 60) & (f0_values < 1000)]
            
            if len(valid_f0) < 10:
                return 0.0
            
            # 计算相邻帧的周期差
            periods = 1.0 / valid_f0
            period_diffs = np.abs(np.diff(periods))
            
            # Jitter (local) = average(|T(i) - T(i+1)|) / average(T) * 100%
            mean_period = np.mean(periods[:-1])  # 使用较短的数组长度
            if mean_period == 0:
                return 0.0
            
            jitter = np.mean(period_diffs) / mean_period * 100
            
            # 限制在合理范围 (0-5%)
            return float(np.clip(jitter, 0, 5))
            
        except Exception:
            return 0.0
    
    def _calculate_shimmer(self, y: np.ndarray, bin_times: np.ndarray, sr: int) -> float:
        """
        计算Shimmer (振幅微扰)
        反映相邻周期间振幅的变化程度
        
        Returns:
            Shimmer百分比 (典型值: 3%-10%，健康声带<6%)
        """
        try:
            start_sample = int(bin_times[0] * sr) if len(bin_times) > 0 else 0
            end_sample = int(bin_times[-1] * sr) if len(bin_times) > 0 else len(y)
            start_sample = max(0, start_sample)
            end_sample = min(len(y), end_sample)
            
            if end_sample - start_sample < sr * 0.1:
                return 0.0
            
            segment = y[start_sample:end_sample]
            
            # 计算短时帧能量
            frame_length = int(sr * 0.02)  # 20ms帧
            hop_length = int(sr * 0.01)    # 10ms步长
            
            frames = librosa.util.frame(segment, frame_length=frame_length, hop_length=hop_length)
            amplitudes = np.max(np.abs(frames), axis=0)
            
            if len(amplitudes) < 10:
                return 0.0
            
            # Shimmer (local) = average(|A(i) - A(i+1)|) / average(A) * 100%
            amp_diffs = np.abs(np.diff(amplitudes))
            mean_amp = np.mean(amplitudes[:-1])
            
            if mean_amp == 0:
                return 0.0
            
            shimmer = np.mean(amp_diffs) / mean_amp * 100
            
            # 限制在合理范围 (0-15%)
            return float(np.clip(shimmer, 0, 15))
            
        except Exception:
            return 0.0
    
    def _calculate_singers_formant(self, spec: np.ndarray, feature_frames: List[int], 
                                    freqs: np.ndarray) -> float:
        """
        计算Singer's Formant (歌手共振峰) 能量
        频率范围: 2.5-4kHz (男高音可达3.5kHz)
        
        Returns:
            相对于整体频谱的能量(dB)
        """
        try:
            if not feature_frames:
                return 0.0
            
            # 使用中间帧作为代表
            frame_idx = feature_frames[len(feature_frames) // 2]
            if frame_idx >= spec.shape[1]:
                return 0.0
            
            spec_frame = spec[:, frame_idx]
            
            # Singer's Formant频段 (2.5-4kHz)
            sf_band = (freqs >= 2500) & (freqs <= 4000)
            # 参考频段 (1-2kHz)
            ref_band = (freqs >= 1000) & (freqs <= 2000)
            
            sf_energy = np.mean(spec_frame[sf_band]) if np.any(sf_band) else 1e-10
            ref_energy = np.mean(spec_frame[ref_band]) if np.any(ref_band) else 1e-10
            
            # 转换为dB差值
            sf_db = 20 * np.log10(sf_energy / ref_energy + 1e-10)
            
            # 限制范围 (-10 to +10 dB)
            return float(np.clip(sf_db, -10, 10))
            
        except Exception:
            return 0.0
    
    def _calculate_harmonic_tilt(self, y: np.ndarray, f0: float, 
                                  bin_times: np.ndarray, sr: int) -> float:
        """
        计算谐波衰减率 (1st到5th泛音的能量衰减斜率)
        换声时，高声区的高次谐波衰减更快
        
        Returns:
            衰减斜率 (dB/octave)，负值表示衰减
        """
        try:
            if f0 <= 0 or len(bin_times) == 0:
                return 0.0
            
            start_sample = int(bin_times[0] * sr)
            end_sample = int(bin_times[-1] * sr)
            start_sample = max(0, start_sample)
            end_sample = min(len(y), end_sample)
            
            if end_sample - start_sample < sr * 0.05:  # 至少50ms
                return 0.0
            
            segment = y[start_sample:end_sample]
            
            # 计算频谱
            spec = np.abs(np.fft.rfft(segment))
            freqs_fft = np.fft.rfftfreq(len(segment), 1/sr)
            
            # 提取前5个谐波的能量
            harmonic_energies = []
            harmonic_numbers = []
            
            for i in range(1, 6):  # 1st到5th谐波
                harmonic_freq = f0 * i
                if harmonic_freq > freqs_fft[-1]:
                    break
                
                # 找到最近的频率bin
                idx = np.argmin(np.abs(freqs_fft - harmonic_freq))
                # 取周围3个bin的平均
                energy = np.mean(spec[max(0, idx-1):min(len(spec), idx+2)])
                harmonic_energies.append(energy)
                harmonic_numbers.append(i)
            
            if len(harmonic_energies) < 3:
                return 0.0
            
            # 计算log能量 vs log谐波次数的斜率
            log_energies = np.log(np.array(harmonic_energies) + 1e-10)
            log_harmonics = np.log(np.array(harmonic_numbers))
            
            # 线性拟合
            slope = np.polyfit(log_harmonics, log_energies, 1)[0]
            
            # 转换为dB/octave (乘以 20/log(2) ≈ 28.85)
            tilt_db_per_octave = slope * 20 / np.log(2)
            
            # 限制范围 (-30 to 0 dB/octave)
            return float(np.clip(tilt_db_per_octave, -30, 0))
            
        except Exception:
            return 0.0


class VocalConstraintFilter:
    """
    声乐约束过滤器
    基于声乐理论定义的理论换声区范围
    """
    
    # 理论换声点定义 (Hz)
    # 男声: 第一换声点 E3-B3 (165-247Hz), 第二换声点 A3-E4 (220-330Hz)
    # 女声: 第一换声点 A3-C#4 (220-277Hz), 第二换声点 D4-G4 (294-392Hz)
    
    PASSAGGIO_RANGES = {
        VoiceGender.MALE: {
            PassaggioType.FIRST: (165, 247),   # E3 - B3
            PassaggioType.SECOND: (220, 330)   # A3 - E4
        },
        VoiceGender.FEMALE: {
            PassaggioType.FIRST: (220, 277),   # A3 - C#4
            PassaggioType.SECOND: (294, 392)   # D4 - G4
        }
    }
    
    # 容忍度（半音）
    TOLERANCE_SEMITONES = 2
    
    def __init__(self, gender: VoiceGender = VoiceGender.UNKNOWN):
        self.gender = gender
        
    def set_gender(self, gender: VoiceGender):
        self.gender = gender
        
    def get_theoretical_range(self, passaggio_type: PassaggioType) -> Tuple[float, float]:
        """获取理论换声区范围"""
        if self.gender == VoiceGender.UNKNOWN:
            # 如果性别未知，返回合并范围
            male_range = self.PASSAGGIO_RANGES[VoiceGender.MALE].get(passaggio_type, (0, 0))
            female_range = self.PASSAGGIO_RANGES[VoiceGender.FEMALE].get(passaggio_type, (0, 0))
            return (min(male_range[0], female_range[0]), 
                    max(male_range[1], female_range[1]))
        return self.PASSAGGIO_RANGES[self.gender].get(passaggio_type, (0, 0))
    
    def is_in_range(self, freq_hz: float, passaggio_type: PassaggioType) -> bool:
        """检查频率是否在理论换声区内（含容忍度）"""
        low, high = self.get_theoretical_range(passaggio_type)
        
        # 应用容忍度（2半音 ≈ 12%频率变化）
        tolerance_factor = 2 ** (self.TOLERANCE_SEMITONES / 12)
        low_adj = low / tolerance_factor
        high_adj = high * tolerance_factor
        
        return low_adj <= freq_hz <= high_adj
    
    def classify_passaggio_type(self, freq_hz: float) -> PassaggioType:
        """根据频率判断可能的换声点类型"""
        first_range = self.get_theoretical_range(PassaggioType.FIRST)
        second_range = self.get_theoretical_range(PassaggioType.SECOND)
        
        # 第一换声点范围：165-247Hz（男）或 220-277Hz（女）
        # 第二换声点范围：220-330Hz（男）或 294-392Hz（女）
        
        # 简单规则：
        # 如果频率在两个范围的分界点以下，优先考虑第一换声点
        # 如果频率在两个范围的分界点以上，优先考虑第二换声点
        # 分界点取两个范围的中点
        
        midpoint = (first_range[1] + second_range[0]) / 2
        
        if freq_hz <= midpoint:
            return PassaggioType.FIRST
        else:
            return PassaggioType.SECOND


class TransitionDetector:
    """
    换声点检测器
    基于相邻bin的特征变化检测换声点
    支持Phase 1和Phase 2特征
    """
    
    # 关键参数 (调优后)
    MFCC1_DROP_THRESHOLD = 10       # 降低阈值提高敏感度
    CONTINUOUS_BINS_THRESHOLD = 2   # 降低持续bin数要求
    CONFIDENCE_BASE = 0.4           # 降低基础置信度
    
    # 理论范围权重 (调优)
    IN_RANGE_BONUS = 0.35           # 在理论范围内大幅加分
    OUT_RANGE_PENALTY = 0.4         # 不在范围内大幅减分
    
    # Phase 2 高级参数
    HNR_DROP_THRESHOLD = 2.5        # HNR下降阈值(dB)
    JITTER_INCREASE_THRESHOLD = 0.25 # Jitter增加阈值(%)
    SHIMMER_INCREASE_THRESHOLD = 1.5 # Shimmer增加阈值(%)
    FORMANT_DROP_THRESHOLD = 1.5    # Singer's Formant下降阈值(dB)
    
    def __init__(self, constraint_filter: VocalConstraintFilter):
        self.constraint_filter = constraint_filter
        
    def detect(self, bins: List[PitchBin]) -> List[TransitionCandidate]:
        """
        检测换声点候选
        
        判定逻辑：
        1. MFCC 1显著下降（低频能量减少）
        2. MFCC 7-12同步下降（高频泛音减少）
        3. 持续多个bin的变化
        4. 在理论换声区范围内
        """
        if len(bins) < self.CONTINUOUS_BINS_THRESHOLD + 1:
            return []
        
        candidates = []
        
        # 计算相邻bin间的差异
        for i in range(len(bins) - 1):
            curr = bins[i]
            next_bin = bins[i + 1]
            
            # 检查特征变化
            features_changed = []
            confidence = self.CONFIDENCE_BASE
            
            # 1. MFCC 1变化（低频能量）
            mfcc1_curr = curr.features.get('mfcc_1_mean', 0)
            mfcc1_next = next_bin.features.get('mfcc_1_mean', 0)
            mfcc1_drop = mfcc1_curr - mfcc1_next
            
            if mfcc1_drop > self.MFCC1_DROP_THRESHOLD:
                features_changed.append('mfcc_1_drop')
                confidence += 0.2
                
            # 2. MFCC 7-12变化（高频泛音）
            mfcc_high_curr = curr.features.get('mfcc_7_12_mean', 0)
            mfcc_high_next = next_bin.features.get('mfcc_7_12_mean', 0)
            mfcc_high_drop = mfcc_high_curr - mfcc_high_next
            
            if mfcc_high_drop > 5:  # 同步下降阈值
                features_changed.append('mfcc_7_12_drop')
                confidence += 0.15
                
            # 3. 频谱质心变化（亮度）
            centroid_curr = curr.features.get('centroid_mean', 0)
            centroid_next = next_bin.features.get('centroid_mean', 0)
            
            if abs(centroid_next - centroid_curr) > 200:  # 200Hz变化
                features_changed.append('centroid_change')
                confidence += 0.1
            
            # 4. 频谱斜率变化
            slope_curr = curr.features.get('spectral_slope', 0)
            slope_next = next_bin.features.get('spectral_slope', 0)
            
            if abs(slope_next - slope_curr) > 0.5:
                features_changed.append('slope_change')
                confidence += 0.05
            
            # === Phase 2: 高级声学特征变化 ===
            
            # 5. HNR变化（谐波噪声比）- 换声时声带闭合变化
            hnr_curr = curr.features.get('hnr_detailed', 0)
            hnr_next = next_bin.features.get('hnr_detailed', 0)
            hnr_drop = hnr_curr - hnr_next
            
            if hnr_drop > self.HNR_DROP_THRESHOLD:  # HNR下降 > 3dB
                features_changed.append('hnr_drop')
                confidence += 0.15
            
            # 6. Jitter变化（基频微扰）- 换声时频率稳定性下降
            jitter_curr = curr.features.get('jitter_percent', 0)
            jitter_next = next_bin.features.get('jitter_percent', 0)
            jitter_increase = jitter_next - jitter_curr
            
            if jitter_increase > self.JITTER_INCREASE_THRESHOLD:
                features_changed.append('jitter_increase')
                confidence += 0.12
            
            # 7. Shimmer变化（振幅微扰）- 换声时振幅稳定性下降
            shimmer_curr = curr.features.get('shimmer_percent', 0)
            shimmer_next = next_bin.features.get('shimmer_percent', 0)
            shimmer_increase = shimmer_next - shimmer_curr
            
            if shimmer_increase > self.SHIMMER_INCREASE_THRESHOLD:
                features_changed.append('shimmer_increase')
                confidence += 0.10
            
            # 8. Singer's Formant变化 - 换声时歌手共振峰能量变化
            formant_curr = curr.features.get('singers_formant_db', 0)
            formant_next = next_bin.features.get('singers_formant_db', 0)
            formant_drop = formant_curr - formant_next
            
            if abs(formant_drop) > self.FORMANT_DROP_THRESHOLD:
                features_changed.append('singers_formant_change')
                confidence += 0.10
            
            # 9. 谐波衰减率变化 - 换声时高次谐波衰减模式改变
            tilt_curr = curr.features.get('harmonic_tilt', 0)
            tilt_next = next_bin.features.get('harmonic_tilt', 0)
            tilt_change = abs(tilt_next - tilt_curr)
            
            if tilt_change > 5:  # 衰减斜率变化 > 5dB/octave
                features_changed.append('harmonic_tilt_change')
                confidence += 0.08
            
            # 检查是否是持续变化（向前看）
            if i < len(bins) - self.CONTINUOUS_BINS_THRESHOLD:
                continuous_drop = True
                total_mfcc1_drop = mfcc1_drop
                
                for j in range(1, self.CONTINUOUS_BINS_THRESHOLD):
                    b1 = bins[i + j]
                    b2 = bins[i + j + 1]
                    drop = b1.features.get('mfcc_1_mean', 0) - b2.features.get('mfcc_1_mean', 0)
                    if drop < self.MFCC1_DROP_THRESHOLD * 0.5:  # 允许50%的阈值
                        continuous_drop = False
                        break
                    total_mfcc1_drop += drop
                
                if continuous_drop and total_mfcc1_drop > self.MFCC1_DROP_THRESHOLD * 1.5:
                    features_changed.append('continuous_drop')
                    confidence += 0.2
            
            # 如果至少有两个特征变化，视为候选
            if len(features_changed) >= 2:
                avg_freq = (curr.center_freq + next_bin.center_freq) / 2
                
                # 判断换声点类型
                passaggio_type = self.constraint_filter.classify_passaggio_type(avg_freq)
                
                # 检查是否在理论范围内 - 调优后更强的约束
                in_range = self.constraint_filter.is_in_range(avg_freq, passaggio_type)
                
                if in_range:
                    confidence += self.IN_RANGE_BONUS  # 大幅加分
                else:
                    confidence -= self.OUT_RANGE_PENALTY  # 大幅减分
                    # 如果远离理论范围，可能需要额外惩罚
                    first_range = self.constraint_filter.get_theoretical_range(PassaggioType.FIRST)
                    second_range = self.constraint_filter.get_theoretical_range(PassaggioType.SECOND)
                    all_range = (min(first_range[0], second_range[0]), 
                                max(first_range[1], second_range[1]))
                    
                    # 如果完全不在任何换声区范围内，进一步惩罚
                    if not (all_range[0] * 0.8 <= avg_freq <= all_range[1] * 1.2):
                        confidence -= 0.2
                
                candidates.append(TransitionCandidate(
                    pitch_hz=avg_freq,
                    pitch_note=curr.note_name,
                    midi_note=curr.center_midi,
                    confidence=min(1.0, max(0, confidence)),
                    features_changed=features_changed,
                    passaggio_type=passaggio_type,
                    is_in_theoretical_range=in_range
                ))
        
        # 合并相近的候选（去重）
        return self._merge_close_candidates(candidates)
    
    def _merge_close_candidates(self, candidates: List[TransitionCandidate], 
                                 min_semitones: int = 2) -> List[TransitionCandidate]:
        """合并间隔小于min_semitones的候选点"""
        if not candidates:
            return []
        
        # 按音高排序
        sorted_candidates = sorted(candidates, key=lambda x: x.pitch_hz)
        
        merged = []
        current_group = [sorted_candidates[0]]
        
        for i in range(1, len(sorted_candidates)):
            curr = sorted_candidates[i]
            prev_avg_freq = np.mean([c.pitch_hz for c in current_group])
            
            # 计算半音距离
            semitone_dist = 12 * abs(np.log2(curr.pitch_hz / prev_avg_freq))
            
            if semitone_dist < min_semitones:
                current_group.append(curr)
            else:
                # 合并当前组
                merged.append(self._select_best_candidate(current_group))
                current_group = [curr]
        
        # 处理最后一组
        if current_group:
            merged.append(self._select_best_candidate(current_group))
        
        return merged
    
    def _select_best_candidate(self, group: List[TransitionCandidate]) -> TransitionCandidate:
        """从一组候选中选择最佳的一个"""
        # 选择置信度最高的
        return max(group, key=lambda x: x.confidence)


class PassaggioDetector:
    """
    换声点检测主类
    整合所有组件完成检测流程
    """
    
    def __init__(self, sr: int = 22050):
        self.sr = sr
        self.aggregator = PitchBinAggregator(bin_size_semitones=1.0)
        self.feature_extractor = FeatureExtractor(sr=sr)
        self.constraint_filter = VocalConstraintFilter()
        self.transition_detector = TransitionDetector(self.constraint_filter)
        
    def detect(self, y: np.ndarray, sr: int, 
               pitch_data: Dict,
               physiological: Optional[Dict] = None) -> Dict:
        """
        主检测流程
        
        Args:
            y: 音频信号
            sr: 采样率
            pitch_data: 音高数据 {'times': [], 'freq': []}
            physiological: 生理声部分类结果（用于设置性别约束）
        
        Returns:
            检测结果字典
        """
        # 重采样到目标采样率
        if sr != self.sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.sr)
        
        # 设置性别约束
        if physiological:
            gender_str = physiological.get('gender', 'unknown')
            if gender_str == 'male':
                self.constraint_filter.set_gender(VoiceGender.MALE)
            elif gender_str == 'female':
                self.constraint_filter.set_gender(VoiceGender.FEMALE)
        
        # Step 1: 音高分bin聚合
        bins = self.aggregator.aggregate(y, self.sr, pitch_data)
        
        if not bins:
            return {
                'detected': False,
                'reason': '有效音高数据不足',
                'candidates': [],
                'bins_count': 0
            }
        
        # Step 2: 特征提取
        bins = self.feature_extractor.extract_for_bins(y, bins, pitch_data)
        
        if len(bins) < 4:
            return {
                'detected': False,
                'reason': '有效音高bin数量不足',
                'candidates': [],
                'bins_count': len(bins)
            }
        
        # Step 3: 候选点检测
        candidates = self.transition_detector.detect(bins)
        
        # Step 4: 生成结果
        return self._generate_result(candidates, bins, physiological)
    
    def _generate_result(self, candidates: List[TransitionCandidate], 
                        bins: List[PitchBin],
                        physiological: Optional[Dict]) -> Dict:
        """生成最终检测结果"""
        
        # 按频率排序（从低到高）
        candidates = sorted(candidates, key=lambda x: x.pitch_hz)
        
        # 重新分类换声点类型（基于频率顺序）
        # 第一换声点应该在较低频率，第二换声点在较高频率
        # 两者至少相差 3个半音（约18%频率差）
        
        MIN_PASSAGGIO_SEPARATION = 3  # 半音
        
        best_first = None
        best_second = None
        
        if len(candidates) == 1:
            # 只有一个候选点，根据频率判断类型
            c = candidates[0]
            freq = c.pitch_hz
            
            # 根据生理性别判断
            gender = physiological.get('gender', 'male') if physiological else 'male'
            if gender == 'male':
                # 男声：第一换声区 165-247Hz，第二换声区 220-330Hz
                if freq < 260:
                    best_first = c
                    c.passaggio_type = PassaggioType.FIRST  # 更新类型
                else:
                    best_second = c
                    c.passaggio_type = PassaggioType.SECOND  # 更新类型
            else:
                # 女声：第一换声区 220-277Hz，第二换声区 294-392Hz
                if freq < 285:
                    best_first = c
                    c.passaggio_type = PassaggioType.FIRST
                else:
                    best_second = c
                    c.passaggio_type = PassaggioType.SECOND
                    
        elif len(candidates) >= 2:
            # 有两个或更多候选点
            # 选择频率最低且高置信度的作为第一换声点
            # 选择频率最高且高置信度的作为第二换声点
            # 确保两者有足够间隔
            
            # 按频率排序后，从低到高尝试分配
            valid_pairs = []
            
            for i, first_cand in enumerate(candidates):
                for second_cand in candidates[i+1:]:
                    # 计算半音距离
                    semitone_dist = 12 * np.log2(second_cand.pitch_hz / first_cand.pitch_hz)
                    
                    if semitone_dist >= MIN_PASSAGGIO_SEPARATION:
                        # 计算这对候选点的综合置信度
                        combined_confidence = first_cand.confidence + second_cand.confidence
                        valid_pairs.append((first_cand, second_cand, combined_confidence, semitone_dist))
            
            if valid_pairs:
                # 选择综合置信度最高的一对
                best_pair = max(valid_pairs, key=lambda x: x[2])
                best_first = best_pair[0]
                best_second = best_pair[1]
                # 更新类型标记
                best_first.passaggio_type = PassaggioType.FIRST
                best_second.passaggio_type = PassaggioType.SECOND
            else:
                # 没有满足间隔要求的配对，选择置信度最高的一个
                best_by_conf = max(candidates, key=lambda x: x.confidence)
                freq = best_by_conf.pitch_hz
                
                # 根据频率和生理性别判断类型
                gender = physiological.get('gender', 'male') if physiological else 'male'
                if gender == 'male':
                    if freq < 260:
                        best_first = best_by_conf
                        best_by_conf.passaggio_type = PassaggioType.FIRST
                    else:
                        best_second = best_by_conf
                        best_by_conf.passaggio_type = PassaggioType.SECOND
                else:
                    if freq < 285:
                        best_first = best_by_conf
                        best_by_conf.passaggio_type = PassaggioType.FIRST
                    else:
                        best_second = best_by_conf
                        best_by_conf.passaggio_type = PassaggioType.SECOND
        
        # 构建结果 - 确保类型标记正确
        result = {
            'detected': len(candidates) > 0,
            'method': '音高分bin多特征融合检测',
            'bins_analyzed': len(bins),
            'candidates_total': len(candidates),
            'first_passaggio': self._candidate_to_dict(best_first, PassaggioType.FIRST) if best_first else None,
            'second_passaggio': self._candidate_to_dict(best_second, PassaggioType.SECOND) if best_second else None,
            'all_candidates': [self._candidate_to_dict(c) for c in candidates[:5]],
            'pitch_range_covered': {
                'lowest': bins[0].note_name if bins else None,
                'highest': bins[-1].note_name if bins else None,
                'hz_range': [bins[0].center_freq, bins[-1].center_freq] if bins else None
            }
        }
        
        # 添加评估信息
        if candidates:
            high_confidence = [c for c in candidates if c.confidence > 0.8]
            medium_confidence = [c for c in candidates if 0.5 <= c.confidence <= 0.8]
            
            result['confidence_summary'] = {
                'high': len(high_confidence),
                'medium': len(medium_confidence),
                'low': len(candidates) - len(high_confidence) - len(medium_confidence)
            }
            
            result['assessment'] = self._generate_assessment(
                best_first, best_second, physiological, len(candidates)
            )
        else:
            result['assessment'] = "未检测到明显换声点，换声可能较平滑或歌曲音域不足"
        
        return result
    
    def _candidate_to_dict(self, c: TransitionCandidate, 
                          forced_type: PassaggioType = None) -> Dict:
        """候选对象转字典"""
        ptype = forced_type if forced_type else c.passaggio_type
        return {
            'pitch_hz': round(c.pitch_hz, 1),
            'pitch_note': c.pitch_note,
            'confidence': round(c.confidence, 2),
            'passaggio_type': ptype.value,
            'features_changed': c.features_changed,
            'in_theoretical_range': c.is_in_theoretical_range
        }
    
    def _generate_assessment(self, first: Optional[TransitionCandidate],
                            second: Optional[TransitionCandidate],
                            physiological: Optional[Dict],
                            total_candidates: int) -> str:
        """生成评估文本"""
        parts = []
        
        if first:
            parts.append(f"第一换声点约在 {first.pitch_note} ({first.pitch_hz:.0f}Hz)，置信度{first.confidence:.0%}")
        
        if second:
            parts.append(f"第二换声点约在 {second.pitch_note} ({second.pitch_hz:.0f}Hz)，置信度{second.confidence:.0%}")
        
        if physiological:
            theoretical = physiological.get('passaggio_points', [None, None])
            if first and theoretical[0] and theoretical[0] != 'Unknown':
                parts.append(f"理论第一换声点为{theoretical[0]}")
            if second and len(theoretical) > 1 and theoretical[1] and theoretical[1] != 'Unknown':
                parts.append(f"理论第二换声点为{theoretical[1]}")
        
        if total_candidates <= 3:
            parts.append("换声特征明显，音色变化集中")
        elif total_candidates <= 8:
            parts.append("换声有一定波动，建议针对性练习")
        else:
            parts.append("检测到较多音色变化点，换声技术可能需要调整")
        
        return "；".join(parts)


class MultiSongValidator:
    """
    多首歌交叉验证器 (Phase 2)
    
    同一歌手有多首不同音域录音时使用
    验证逻辑：
    - 多首歌在同一位置检测到换声点 → 高置信度生理换声点
    - 仅单首歌出现 → 标记为"技术换声"降低权重
    """
    
    # 一致性阈值：位置差 < 3半音 (约18%频率差异)
    CONSISTENCY_THRESHOLD_SEMITONES = 3
    
    def __init__(self):
        self.results = []  # 存储多首歌的检测结果
    
    def add_result(self, result: Dict, song_name: str = None):
        """添加一首歌的检测结果"""
        self.results.append({
            'result': result,
            'song': song_name or f"song_{len(self.results)+1}"
        })
    
    def validate(self) -> Dict:
        """
        执行交叉验证
        
        Returns:
            验证结果，包含生理换声点和技术换声点的区分
        """
        if not self.results:
            return {'error': '没有检测结果可供验证'}
        
        if len(self.results) == 1:
            return {
                'note': '只有一首歌，无法进行交叉验证',
                'passaggio_points': self._extract_points_from_single(self.results[0]['result']),
                'confidence': 'medium'
            }
        
        # 提取所有第一换声点和第二换声点
        all_first = []
        all_second = []
        
        for item in self.results:
            res = item['result']
            song = item['song']
            
            first = res.get('first_passaggio')
            if first:
                all_first.append({
                    'freq': first['pitch_hz'],
                    'note': first['pitch_note'],
                    'confidence': first['confidence'],
                    'song': song
                })
            
            second = res.get('second_passaggio')
            if second:
                all_second.append({
                    'freq': second['pitch_hz'],
                    'note': second['pitch_note'],
                    'confidence': second['confidence'],
                    'song': song
                })
        
        # 聚类分析
        first_clusters = self._cluster_points(all_first)
        second_clusters = self._cluster_points(all_second)
        
        # 判断哪些是生理换声点，哪些是技术换声点
        physiological_first = self._identify_physiological_passaggio(first_clusters)
        physiological_second = self._identify_physiological_passaggio(second_clusters)
        
        return {
            'songs_analyzed': len(self.results),
            'first_passaggio': {
                'physiological': physiological_first,
                'all_clusters': first_clusters
            },
            'second_passaggio': {
                'physiological': physiological_second,
                'all_clusters': second_clusters
            },
            'consistency_assessment': self._generate_consistency_assessment(
                physiological_first, physiological_second, len(self.results)
            )
        }
    
    def _cluster_points(self, points: List[Dict]) -> List[Dict]:
        """对检测点进行聚类（简单距离聚类）"""
        if not points:
            return []
        
        # 按频率排序
        sorted_points = sorted(points, key=lambda x: x['freq'])
        
        clusters = []
        current_cluster = [sorted_points[0]]
        
        for i in range(1, len(sorted_points)):
            curr = sorted_points[i]
            prev_freq = np.mean([p['freq'] for p in current_cluster])
            
            # 计算半音距离
            semitone_dist = 12 * abs(np.log2(curr['freq'] / prev_freq))
            
            if semitone_dist <= self.CONSISTENCY_THRESHOLD_SEMITONES:
                current_cluster.append(curr)
            else:
                clusters.append(self._summarize_cluster(current_cluster))
                current_cluster = [curr]
        
        if current_cluster:
            clusters.append(self._summarize_cluster(current_cluster))
        
        return clusters
    
    def _summarize_cluster(self, cluster: List[Dict]) -> Dict:
        """总结一个聚类的信息"""
        freqs = [p['freq'] for p in cluster]
        confs = [p['confidence'] for p in cluster]
        songs = [p['song'] for p in cluster]
        
        return {
            'count': len(cluster),
            'mean_freq': float(np.mean(freqs)),
            'std_freq': float(np.std(freqs)),
            'mean_note': cluster[0]['note'],  # 使用第一个作为代表
            'mean_confidence': float(np.mean(confs)),
            'songs': songs,
            'is_physiological': len(cluster) >= 2  # 至少2首歌一致才算生理换声点
        }
    
    def _identify_physiological_passaggio(self, clusters: List[Dict]) -> Optional[Dict]:
        """识别生理换声点（多首歌一致）"""
        physiological = [c for c in clusters if c['is_physiological']]
        
        if not physiological:
            return None
        
        # 选择歌曲数最多的聚类
        best = max(physiological, key=lambda x: x['count'])
        
        return {
            'pitch_hz': round(best['mean_freq'], 1),
            'pitch_note': best['mean_note'],
            'confidence': round(best['mean_confidence'], 2),
            'songs_count': best['count'],
            'songs': best['songs'],
            'type': 'physiological/生理换声点'
        }
    
    def _extract_points_from_single(self, result: Dict) -> List[Dict]:
        """从单个结果中提取换声点列表"""
        points = []
        
        first = result.get('first_passaggio')
        if first:
            points.append({
                'type': 'first',
                'pitch_hz': first['pitch_hz'],
                'pitch_note': first['pitch_note'],
                'confidence': first['confidence']
            })
        
        second = result.get('second_passaggio')
        if second:
            points.append({
                'type': 'second',
                'pitch_hz': second['pitch_hz'],
                'pitch_note': second['pitch_note'],
                'confidence': second['confidence']
            })
        
        return points
    
    def _generate_consistency_assessment(self, first: Optional[Dict], 
                                         second: Optional[Dict],
                                         total_songs: int) -> str:
        """生成一致性评估文本"""
        parts = []
        
        if first:
            if first['songs_count'] >= total_songs * 0.7:  # 70%以上歌曲一致
                parts.append(f"第一换声点在{first['songs_count']}/{total_songs}首歌中一致，" 
                           f"位置{first['pitch_note']}({first['pitch_hz']}Hz)，确认为生理换声点")
            else:
                parts.append(f"第一换声点在{first['songs_count']}/{total_songs}首歌中出现，" 
                           f"可能存在技术换声差异")
        
        if second:
            if second['songs_count'] >= total_songs * 0.7:
                parts.append(f"第二换声点在{second['songs_count']}/{total_songs}首歌中一致，" 
                           f"位置{second['pitch_note']}({second['pitch_hz']}Hz)，确认为生理换声点")
            else:
                parts.append(f"第二换声点在{second['songs_count']}/{total_songs}首歌中出现")
        
        if not first and not second:
            parts.append("多首歌换声点位置差异较大，建议增加更多样本")
        
        return "；".join(parts)
    
    def clear(self):
        """清空所有结果"""
        self.results = []


# 便捷函数
def detect_passaggio(y: np.ndarray, sr: int, 
                     pitch_data: Dict,
                     physiological: Optional[Dict] = None) -> Dict:
    """
    便捷的换声点检测函数
    
    Example:
        result = detect_passaggio(y, sr, pitch_data, physiological)
        print(f"第一换声点: {result.get('first_passaggio', {})}")
    """
    detector = PassaggioDetector(sr=sr)
    return detector.detect(y, sr, pitch_data, physiological)


def validate_multi_song(results: List[Tuple[np.ndarray, int, Dict, Dict, str]], 
                        physiological: Optional[Dict] = None) -> Dict:
    """
    多首歌交叉验证便捷函数
    
    Args:
        results: 列表，每项为 (audio, sr, pitch_data, physiological, song_name)
        physiological: 统一的生理声部信息（可选）
    
    Returns:
        交叉验证结果
    
    Example:
        songs = [
            (y1, sr1, pitch1, physio1, "song1"),
            (y2, sr2, pitch2, physio2, "song2"),
        ]
        validation = validate_multi_song(songs)
    """
    validator = MultiSongValidator()
    detector = PassaggioDetector()
    
    for y, sr, pitch_data, physio, song_name in results:
        result = detector.detect(y, sr, pitch_data, physio or physiological)
        validator.add_result(result, song_name)
    
    return validator.validate()


# ============ Phase 3: 基频同步分析 ============

class PitchSynchronousAnalyzer:
    """
    基频同步分析器 (Phase 3)
    
    按基频周期重新分帧，分析波形形态变化
    直接反映声带振动模式，物理意义明确，不受颤音干扰
    """
    
    def __init__(self, sr: int = 22050):
        self.sr = sr
        
    def analyze(self, y: np.ndarray, f0: float, 
                times: np.ndarray = None) -> Dict[str, float]:
        """
        基频同步分析
        
        Args:
            y: 音频信号
            f0: 该音高bin的中心频率(Hz)
            times: 该bin对应的时间点
            
        Returns:
            基频同步特征字典
        """
        if f0 <= 0 or f0 > 1000:
            return self._empty_features()
        
        # 计算基音周期（样本数）
        period_samples = int(self.sr / f0)
        
        if period_samples < 10 or len(y) < period_samples * 4:
            return self._empty_features()
        
        # 1. 波形对称性分析 (闭合相vs开放相比例)
        symmetry = self._analyze_waveform_symmetry(y, period_samples)
        
        # 2. 谐波结构精确分析 (1st到5th泛音能量比)
        harmonic_structure = self._analyze_harmonic_structure(y, f0)
        
        # 3. 闭合相检测 (Glottal Closure Instant)
        gci_features = self._analyze_gci(y, period_samples)
        
        # 4. 气流泄漏检测 (气息声比例)
        breathiness = self._analyze_breathiness(y, f0)
        
        return {
            'waveform_skewness': symmetry['skewness'],
            'closure_ratio': symmetry['closure_ratio'],
            'harmonic_ratio_1_3': harmonic_structure['h1_h3_ratio'],
            'harmonic_ratio_1_5': harmonic_structure['h1_h5_ratio'],
            'gci_regularity': gci_features['regularity'],
            'gci_sharpness': gci_features['sharpness'],
            'breathiness_index': breathiness['index'],
            'noise_floor': breathiness['noise_floor'],
            'periodicity': self._calculate_periodicity(y, period_samples)
        }
    
    def _analyze_waveform_symmetry(self, y: np.ndarray, 
                                    period_samples: int) -> Dict[str, float]:
        """
        分析波形对称性
        换声时，闭合相(negative peak)与开放相(positive peak)比例变化
        
        Returns:
            skewness: 偏度 (-1到1，0为对称)
            closure_ratio: 闭合相占比
        """
        try:
            # 按周期分段
            n_periods = len(y) // period_samples
            if n_periods < 3:
                return {'skewness': 0, 'closure_ratio': 0.5}
            
            periods = []
            for i in range(n_periods):
                start = i * period_samples
                end = start + period_samples
                periods.append(y[start:end])
            
            # 对齐周期（以峰值位置）
            aligned_periods = []
            for period in periods:
                peak_idx = np.argmax(np.abs(period))
                # 循环移位使峰值居中
                shifted = np.roll(period, period_samples // 2 - peak_idx)
                aligned_periods.append(shifted)
            
            # 计算平均周期波形
            mean_period = np.mean(aligned_periods, axis=0)
            
            # 计算偏度
            skewness = skew(mean_period)
            
            # 计算闭合相占比 (negative portion)
            negative_samples = np.sum(mean_period < 0)
            closure_ratio = negative_samples / len(mean_period)
            
            return {
                'skewness': float(np.clip(skewness, -1, 1)),
                'closure_ratio': float(closure_ratio)
            }
            
        except Exception:
            return {'skewness': 0, 'closure_ratio': 0.5}
    
    def _analyze_harmonic_structure(self, y: np.ndarray, 
                                     f0: float) -> Dict[str, float]:
        """
        精确分析谐波结构
        使用高分辨率FFT提取1st到5th泛音能量
        
        Returns:
            h1_h3_ratio: 1st与3rd泛音能量比 (dB)
            h1_h5_ratio: 1st与5th泛音能量比 (dB)
        """
        try:
            # 高分辨率FFT
            n_fft = max(4096, 2 ** int(np.ceil(np.log2(len(y)))))
            spectrum = np.abs(np.fft.rfft(y, n=n_fft))
            freqs = np.fft.rfftfreq(n_fft, 1/self.sr)
            
            # 提取谐波能量
            harmonic_energies = []
            for i in range(1, 6):  # 1st到5th
                harmonic_freq = f0 * i
                if harmonic_freq > freqs[-1]:
                    break
                
                # 找到最近的bin
                idx = np.argmin(np.abs(freqs - harmonic_freq))
                # 取周围3个bin的平均（考虑频谱泄漏）
                energy = np.mean(spectrum[max(0, idx-1):min(len(spectrum), idx+2)])
                harmonic_energies.append(energy)
            
            if len(harmonic_energies) < 3:
                return {'h1_h3_ratio': 0, 'h1_h5_ratio': 0}
            
            # 转换为dB并计算比值
            log_energies = 20 * np.log10(np.array(harmonic_energies) + 1e-10)
            
            h1_h3_ratio = log_energies[0] - log_energies[2]  # 1st vs 3rd
            h1_h5_ratio = log_energies[0] - log_energies[4] if len(log_energies) > 4 else 0
            
            return {
                'h1_h3_ratio': float(np.clip(h1_h3_ratio, -30, 30)),
                'h1_h5_ratio': float(np.clip(h1_h5_ratio, -40, 40))
            }
            
        except Exception:
            return {'h1_h3_ratio': 0, 'h1_h5_ratio': 0}
    
    def _analyze_gci(self, y: np.ndarray, 
                     period_samples: int) -> Dict[str, float]:
        """
        检测声门闭合瞬间 (Glottal Closure Instant, GCI)
        分析闭合的规律性和尖锐度
        
        Returns:
            regularity: GCI规律性 (0-1，1表示完全规律)
            sharpness: 闭合瞬间的尖锐度 (dB)
        """
        try:
            # 使用差分检测GCI
            diff = np.diff(y)
            
            # 寻找负向峰值（闭合瞬间）
            from scipy.signal import find_peaks
            peaks, properties = find_peaks(-diff, distance=period_samples * 0.8, 
                                           prominence=np.std(diff))
            
            if len(peaks) < 3:
                return {'regularity': 0.5, 'sharpness': 0}
            
            # 计算GCI间隔的规律性
            intervals = np.diff(peaks)
            interval_cv = np.std(intervals) / (np.mean(intervals) + 1e-10)  # 变异系数
            regularity = max(0, 1 - interval_cv)
            
            # 计算闭合尖锐度（峰值高度）
            peak_heights = -diff[peaks]
            sharpness = 20 * np.log10(np.mean(peak_heights) + 1e-10)
            
            return {
                'regularity': float(np.clip(regularity, 0, 1)),
                'sharpness': float(np.clip(sharpness, -60, 0))
            }
            
        except Exception:
            return {'regularity': 0.5, 'sharpness': 0}
    
    def _analyze_breathiness(self, y: np.ndarray, 
                              f0: float) -> Dict[str, float]:
        """
        分析气流泄漏/气息声
        检测频谱中的噪声成分
        
        Returns:
            index: 气息声指数 (0-1，越高越气息)
            noise_floor: 噪声底 (dB)
        """
        try:
            # 计算频谱
            n_fft = 4096
            spectrum = np.abs(np.fft.rfft(y, n=n_fft))
            freqs = np.fft.rfftfreq(n_fft, 1/self.sr)
            
            # 找到谐波位置
            harmonic_mask = np.zeros_like(freqs, dtype=bool)
            for i in range(1, 8):
                harmonic_freq = f0 * i
                if harmonic_freq > freqs[-1]:
                    break
                idx = np.argmin(np.abs(freqs - harmonic_freq))
                harmonic_mask[max(0, idx-2):min(len(freqs), idx+3)] = True
            
            # 谐波能量 vs 非谐波能量（噪声）
            harmonic_energy = np.mean(spectrum[harmonic_mask])
            noise_energy = np.mean(spectrum[~harmonic_mask])
            
            # 气息声指数
            breathiness = noise_energy / (harmonic_energy + noise_energy + 1e-10)
            
            # 噪声底（非谐波区域的中位数）
            noise_floor = 20 * np.log10(np.median(spectrum[~harmonic_mask]) + 1e-10)
            
            return {
                'index': float(np.clip(breathiness, 0, 1)),
                'noise_floor': float(np.clip(noise_floor, -100, 0))
            }
            
        except Exception:
            return {'index': 0.5, 'noise_floor': -60}
    
    def _calculate_periodicity(self, y: np.ndarray, 
                                period_samples: int) -> float:
        """
        计算周期性（自相关方法）
        
        Returns:
            周期性指数 (0-1，1表示完全周期)
        """
        try:
            # 计算自相关
            corr = correlate(y, y, mode='full')
            corr = corr[len(corr)//2:]
            
            # 归一化
            corr = corr / corr[0]
            
            # 找到第一个峰值（排除lag=0）
            peak_lag = period_samples
            if peak_lag < len(corr):
                periodicity = corr[peak_lag]
            else:
                periodicity = 0.5
            
            return float(np.clip(periodicity, 0, 1))
            
        except Exception:
            return 0.5
    
    def _empty_features(self) -> Dict[str, float]:
        """返回空的特征字典"""
        return {
            'waveform_skewness': 0,
            'closure_ratio': 0.5,
            'harmonic_ratio_1_3': 0,
            'harmonic_ratio_1_5': 0,
            'gci_regularity': 0.5,
            'gci_sharpness': 0,
            'breathiness_index': 0.5,
            'noise_floor': -60,
            'periodicity': 0.5
        }


class Phase3EnhancedDetector:
    """
    Phase 3 增强检测器
    结合基频同步分析改进换声点检测
    """
    
    # Phase 3 判定阈值
    PERIODICITY_DROP_THRESHOLD = 0.15  # 周期性下降阈值
    CLOSURE_RATIO_CHANGE_THRESHOLD = 0.1  # 闭合相比例变化阈值
    HARMONIC_DECAY_CHANGE_THRESHOLD = 5  # 谐波衰减变化阈值(dB)
    
    def __init__(self, sr: int = 22050):
        self.sr = sr
        self.ps_analyzer = PitchSynchronousAnalyzer(sr=sr)
    
    def enhance_detection(self, bins: List[PitchBin], 
                         base_candidates: List[TransitionCandidate],
                         y: np.ndarray,
                         pitch_data: Dict) -> List[TransitionCandidate]:
        """
        使用基频同步分析增强检测结果
        
        Args:
            bins: 音高bins
            base_candidates: Phase 1/2 检测到的候选点
            y: 原始音频
            pitch_data: 音高数据
            
        Returns:
            增强后的候选点列表
        """
        if not base_candidates:
            return []
        
        enhanced_candidates = []
        
        for candidate in base_candidates:
            # 找到对应的bin
            matching_bin = None
            for bin_obj in bins:
                if abs(bin_obj.center_freq - candidate.pitch_hz) < 10:
                    matching_bin = bin_obj
                    break
            
            if matching_bin is None:
                enhanced_candidates.append(candidate)
                continue
            
            # 提取该bin对应的音频段
            times = np.array(pitch_data['times'])
            bin_times = times[matching_bin.frames] if matching_bin.frames else []
            
            if len(bin_times) == 0:
                enhanced_candidates.append(candidate)
                continue
            
            start_sample = int(bin_times[0] * self.sr)
            end_sample = int(bin_times[-1] * self.sr)
            start_sample = max(0, start_sample)
            end_sample = min(len(y), end_sample)
            
            if end_sample - start_sample < self.sr * 0.05:  # 至少50ms
                enhanced_candidates.append(candidate)
                continue
            
            segment = y[start_sample:end_sample]
            
            # 执行基频同步分析
            ps_features = self.ps_analyzer.analyze(segment, matching_bin.center_freq)
            
            # 如果有相邻bin，比较特征变化
            ps_confidence = self._calculate_ps_confidence(
                ps_features, bins, matching_bin, y, pitch_data
            )
            
            # 合并Phase 1/2和Phase 3的置信度
            combined_confidence = (
                candidate.confidence * 0.6 +  # Phase 1/2 权重
                ps_confidence * 0.4           # Phase 3 权重
            )
            
            # 更新候选点
            enhanced_candidate = TransitionCandidate(
                pitch_hz=candidate.pitch_hz,
                pitch_note=candidate.pitch_note,
                midi_note=candidate.midi_note,
                confidence=min(1.0, combined_confidence),
                features_changed=candidate.features_changed + ['ps_analysis'],
                passaggio_type=candidate.passaggio_type,
                is_in_theoretical_range=candidate.is_in_theoretical_range
            )
            
            enhanced_candidates.append(enhanced_candidate)
        
        return enhanced_candidates
    
    def _calculate_ps_confidence(self, ps_features: Dict[str, float],
                                  bins: List[PitchBin],
                                  current_bin: PitchBin,
                                  y: np.ndarray,
                                  pitch_data: Dict) -> float:
        """基于基频同步特征计算置信度"""
        confidence = 0.3  # 基础分
        
        # 找到相邻的bin用于比较
        current_idx = bins.index(current_bin)
        
        if current_idx > 0:
            prev_bin = bins[current_idx - 1]
            
            # 提取相邻bin的音频
            times = np.array(pitch_data['times'])
            prev_times = times[prev_bin.frames] if prev_bin.frames else []
            
            if len(prev_times) > 0:
                start_sample = int(prev_times[0] * self.sr)
                end_sample = int(prev_times[-1] * self.sr)
                start_sample = max(0, start_sample)
                end_sample = min(len(y), end_sample)
                
                if end_sample - start_sample >= self.sr * 0.05:
                    prev_segment = y[start_sample:end_sample]
                    prev_ps = self.ps_analyzer.analyze(prev_segment, prev_bin.center_freq)
                    
                    # 比较周期性变化
                    periodicity_drop = prev_ps['periodicity'] - ps_features['periodicity']
                    if periodicity_drop > self.PERIODICITY_DROP_THRESHOLD:
                        confidence += 0.25
                    
                    # 比较闭合相比例变化
                    closure_change = abs(prev_ps['closure_ratio'] - ps_features['closure_ratio'])
                    if closure_change > self.CLOSURE_RATIO_CHANGE_THRESHOLD:
                        confidence += 0.2
                    
                    # 比较谐波结构变化
                    h1h3_change = abs(prev_ps['harmonic_ratio_1_3'] - ps_features['harmonic_ratio_1_3'])
                    if h1h3_change > self.HARMONIC_DECAY_CHANGE_THRESHOLD:
                        confidence += 0.15
        
        # 单独评估当前bin的特征质量
        if ps_features['periodicity'] > 0.7:  # 高周期性
            confidence += 0.1
        
        if ps_features['breathiness_index'] > 0.3:  # 明显的气息声
            confidence += 0.1
        
        return min(1.0, confidence)


# 更新便捷函数支持Phase 3
def detect_passaggio(y: np.ndarray, sr: int, 
                     pitch_data: Dict,
                     physiological: Optional[Dict] = None,
                     use_phase3: bool = True) -> Dict:
    """
    便捷的换声点检测函数（支持Phase 3）
    
    Args:
        use_phase3: 是否使用基频同步分析增强
    
    Example:
        result = detect_passaggio(y, sr, pitch_data, physiological, use_phase3=True)
        print(f"第一换声点: {result.get('first_passaggio', {})}")
    """
    detector = PassaggioDetector(sr=sr)
    result = detector.detect(y, sr, pitch_data, physiological)
    
    # Phase 3 增强
    if use_phase3 and result.get('detected'):
        # 重新获取bins进行Phase 3分析
        aggregator = PitchBinAggregator(bin_size_semitones=1.0)
        bins = aggregator.aggregate(y, sr, pitch_data)
        
        if bins:
            feature_extractor = FeatureExtractor(sr=sr)
            bins = feature_extractor.extract_for_bins(y, bins, pitch_data)
            
            # 获取原始候选点
            constraint_filter = VocalConstraintFilter()
            if physiological:
                gender_str = physiological.get('gender', 'unknown')
                if gender_str == 'male':
                    constraint_filter.set_gender(VoiceGender.MALE)
                elif gender_str == 'female':
                    constraint_filter.set_gender(VoiceGender.FEMALE)
            
            transition_detector = TransitionDetector(constraint_filter)
            candidates = transition_detector.detect(bins)
            
            # Phase 3 增强
            ps_detector = Phase3EnhancedDetector(sr=sr)
            enhanced_candidates = ps_detector.enhance_detection(
                bins, candidates, y, pitch_data
            )
            
            # 如果Phase 3有结果，更新检测结果
            if enhanced_candidates:
                # 重新生成结果
                result = detector._generate_result(enhanced_candidates, bins, physiological)
                result['method'] = '音高分bin多特征融合 + 基频同步分析 (Phase 1/2/3)'
    
    return result


# ============ 自适应参数优化 ============

class AdaptiveParameterOptimizer:
    """
    自适应参数优化器
    
    根据歌曲音域、歌手特征动态调整检测参数
    """
    
    def __init__(self):
        self.base_params = {
            'mfcc1_drop_threshold': 10,
            'continuous_bins_threshold': 2,
            'confidence_base': 0.4,
            'in_range_bonus': 0.35,
            'out_range_penalty': 0.4,
            'hnr_drop_threshold': 2.5,
            'jitter_increase_threshold': 0.25,
            'formant_drop_threshold': 1.5
        }
    
    def optimize(self, pitch_data: Dict, physiological: Optional[Dict] = None) -> Dict:
        """
        根据输入数据优化参数
        
        Returns:
            优化后的参数字典
        """
        params = self.base_params.copy()
        
        # 分析歌曲音域
        f0 = np.array(pitch_data['freq'])
        f0_valid = f0[(f0 > 60) & (f0 < 1000)]
        
        if len(f0_valid) < 10:
            return params
        
        # 1. 根据音域宽度调整敏感度
        pitch_range = np.percentile(f0_valid, [10, 90])
        range_width = pitch_range[1] / pitch_range[0]  # 音域宽度比
        
        if range_width < 1.5:  # 音域很窄
            params['mfcc1_drop_threshold'] *= 0.8  # 降低阈值提高敏感度
            params['confidence_base'] *= 0.9
        elif range_width > 3.0:  # 音域很宽
            params['continuous_bins_threshold'] += 1  # 增加持续性要求
            params['confidence_base'] *= 1.1
        
        # 2. 根据音高分布调整
        mean_pitch = np.mean(f0_valid)
        
        # 低音歌曲（男低音曲目）
        if mean_pitch < 150:
            params['in_range_bonus'] *= 1.2  # 更依赖理论范围约束
            params['out_range_penalty'] *= 1.3
        # 高音歌曲（女高音或男高音曲目）
        elif mean_pitch > 280:
            params['formant_drop_threshold'] *= 0.8  # 降低Singer's Formant阈值
        
        # 3. 根据生理声部调整
        if physiological:
            voice_type = physiological.get('voice_type', '')
            
            if 'Bass' in voice_type or '男低音' in voice_type:
                # 男低音：更低的换声点，更宽的第一换声区
                params['mfcc1_drop_threshold'] *= 0.9
            elif 'Tenor' in voice_type or '男高音' in voice_type:
                # 男高音：更高的换声点，更依赖高频特征
                params['formant_drop_threshold'] *= 0.85
            elif 'Soprano' in voice_type or '女高音' in voice_type:
                # 女高音：高频区域分析更重要
                params['formant_drop_threshold'] *= 0.8
                params['jitter_increase_threshold'] *= 0.9
        
        # 4. 根据音高稳定性（颤音程度）调整
        pitch_std = np.std(f0_valid)
        pitch_cv = pitch_std / mean_pitch if mean_pitch > 0 else 0
        
        if pitch_cv > 0.15:  # 颤音很强
            params['mfcc1_drop_threshold'] *= 1.2  # 提高阈值避免颤音误检
            params['continuous_bins_threshold'] += 1
        elif pitch_cv < 0.08:  # 颤音很弱
            params['confidence_base'] *= 1.1  # 可以更信任检测结果
        
        return params
    
    def get_adaptive_thresholds(self, pitch_data: Dict, 
                                physiological: Optional[Dict] = None) -> Dict[str, float]:
        """获取自适应阈值（用于报告）"""
        return self.optimize(pitch_data, physiological)


# ============ 可视化模块 ============

class PassaggioVisualizer:
    """
    换声点检测可视化器
    
    生成音高-特征热力图、换声点标记图等
    """
    
    def __init__(self, output_dir: str = None):
        self.output_dir = output_dir or '.'
        
    def create_visualization(self, y: np.ndarray, sr: int,
                           pitch_data: Dict,
                           result: Dict,
                           physiological: Optional[Dict] = None) -> Dict[str, str]:
        """
        创建完整可视化报告
        
        Returns:
            生成的文件路径字典
        """
        output_files = {}
        
        try:
            # 1. 音高-特征热力图
            heatmap_path = self._create_pitch_feature_heatmap(
                y, sr, pitch_data, result, physiological
            )
            if heatmap_path:
                output_files['heatmap'] = heatmap_path
            
            # 2. 时频图 + 换声点标记
            spectrogram_path = self._create_spectrogram_with_markers(
                y, sr, pitch_data, result
            )
            if spectrogram_path:
                output_files['spectrogram'] = spectrogram_path
            
            # 3. 特征对比图
            comparison_path = self._create_feature_comparison(
                y, sr, pitch_data, result
            )
            if comparison_path:
                output_files['comparison'] = comparison_path
            
            # 4. HTML报告
            html_path = self._create_html_report(
                y, sr, pitch_data, result, physiological, output_files
            )
            if html_path:
                output_files['html_report'] = html_path
            
        except Exception as e:
            print(f"Visualization error: {e}")
            import traceback
            traceback.print_exc()
        
        return output_files
    
    def _create_pitch_feature_heatmap(self, y: np.ndarray, sr: int,
                                     pitch_data: Dict,
                                     result: Dict,
                                     physiological: Optional[Dict] = None) -> Optional[str]:
        """
        创建音高-特征热力图
        X轴: 时间, Y轴: 音高bin, 颜色: 特征变化强度
        """
        try:
            import matplotlib
            matplotlib.use('Agg')  # 非交互式后端
            import matplotlib.pyplot as plt
            from matplotlib.patches import Rectangle
            
            # 准备数据
            f0 = np.array(pitch_data['freq'])
            times = np.array(pitch_data['times'])
            
            # 创建音高bins（半音）
            midi_notes = 69 + 12 * np.log2(f0 / 440.0)
            midi_bins = np.arange(int(np.min(midi_notes)) - 1, int(np.max(midi_notes)) + 2)
            
            # 计算每个bin的特征变化
            bin_features = self._compute_bin_features(y, sr, pitch_data, midi_bins)
            
            # 创建图
            fig, axes = plt.subplots(3, 1, figsize=(14, 12))
            
            # 1. 音高曲线
            ax1 = axes[0]
            scatter = ax1.scatter(times, midi_notes, c=f0, cmap='viridis', 
                                 alpha=0.6, s=5)
            ax1.set_ylabel('MIDI Note')
            ax1.set_title('Pitch Contour with Passaggio Detection')
            ax1.grid(True, alpha=0.3)
            plt.colorbar(scatter, ax=ax1, label='Frequency (Hz)')
            
            # 标记换声点
            first = result.get('first_passaggio')
            second = result.get('second_passaggio')
            
            if first:
                first_midi = 69 + 12 * np.log2(first['pitch_hz'] / 440.0)
                ax1.axhline(y=first_midi, color='red', linestyle='--', 
                           label=f"First Passaggio: {first['pitch_note']}")
            if second:
                second_midi = 69 + 12 * np.log2(second['pitch_hz'] / 440.0)
                ax1.axhline(y=second_midi, color='orange', linestyle='--',
                           label=f"Second Passaggio: {second['pitch_note']}")
            
            # 标记理论换声区
            if physiological:
                gender = physiological.get('gender', 'male')
                if gender == 'male':
                    first_range = (165, 247)  # E3-B3
                    second_range = (220, 330)  # A3-E4
                else:
                    first_range = (220, 277)  # A3-C#4
                    second_range = (294, 392)  # D4-G4
                
                for low, high, color, label in [
                    (first_range[0], first_range[1], 'red', 'Theoretical 1st'),
                    (second_range[0], second_range[1], 'orange', 'Theoretical 2nd')
                ]:
                    low_midi = 69 + 12 * np.log2(low / 440.0)
                    high_midi = 69 + 12 * np.log2(high / 440.0)
                    ax1.axhspan(low_midi, high_midi, alpha=0.1, color=color, label=label)
            
            ax1.legend(loc='upper right', fontsize=8)
            
            # 2. MFCC 1 热力图
            ax2 = axes[1]
            if bin_features['mfcc1'] is not None:
                im = ax2.imshow(bin_features['mfcc1'], aspect='auto', 
                               origin='lower', cmap='RdYlBu_r',
                               extent=[times[0], times[-1], midi_bins[0], midi_bins[-1]])
                ax2.set_ylabel('MIDI Note')
                ax2.set_title('MFCC 1 (Low Frequency Energy) Heatmap')
                plt.colorbar(im, ax=ax2, label='MFCC 1 Value')
            
            # 3. 频谱质心热力图
            ax3 = axes[2]
            if bin_features['centroid'] is not None:
                im2 = ax3.imshow(bin_features['centroid'], aspect='auto',
                                origin='lower', cmap='plasma',
                                extent=[times[0], times[-1], midi_bins[0], midi_bins[-1]])
                ax3.set_ylabel('MIDI Note')
                ax3.set_xlabel('Time (s)')
                ax3.set_title('Spectral Centroid Heatmap')
                plt.colorbar(im2, ax=ax3, label='Centroid (Hz)')
            
            plt.tight_layout()
            
            # 保存
            from pathlib import Path
            output_path = Path(self.output_dir) / 'passaggio_heatmap.png'
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            return str(output_path)
            
        except ImportError:
            print("matplotlib not available, skipping heatmap")
            return None
        except Exception as e:
            print(f"Heatmap creation error: {e}")
            return None
    
    def _compute_bin_features(self, y: np.ndarray, sr: int,
                             pitch_data: Dict,
                             midi_bins: np.ndarray) -> Dict:
        """计算每个音高bin的特征"""
        try:
            import librosa
            
            f0 = np.array(pitch_data['freq'])
            times = np.array(pitch_data['times'])
            midi_notes = 69 + 12 * np.log2(f0 / 440.0)
            
            # 创建时间-音高网格
            time_bins = np.linspace(times[0], times[-1], min(100, len(times)))
            
            mfcc1_grid = np.zeros((len(midi_bins)-1, len(time_bins)-1))
            centroid_grid = np.zeros((len(midi_bins)-1, len(time_bins)-1))
            
            # 计算MFCC和频谱质心
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            
            mfcc_times = librosa.frames_to_time(range(mfccs.shape[1]), sr=sr)
            
            for i in range(len(midi_bins)-1):
                for j in range(len(time_bins)-1):
                    # 找到对应的数据点
                    midi_mask = (midi_notes >= midi_bins[i]) & (midi_notes < midi_bins[i+1])
                    time_mask = (times >= time_bins[j]) & (times < time_bins[j+1])
                    
                    if np.any(midi_mask & time_mask):
                        # 获取对应的MFCC值
                        t_center = (time_bins[j] + time_bins[j+1]) / 2
                        mfcc_idx = np.argmin(np.abs(mfcc_times - t_center))
                        
                        if mfcc_idx < mfccs.shape[1]:
                            mfcc1_grid[i, j] = mfccs[0, mfcc_idx]
                            centroid_grid[i, j] = centroids[mfcc_idx]
            
            return {
                'mfcc1': mfcc1_grid,
                'centroid': centroid_grid
            }
            
        except Exception:
            return {'mfcc1': None, 'centroid': None}
    
    def _create_spectrogram_with_markers(self, y: np.ndarray, sr: int,
                                        pitch_data: Dict,
                                        result: Dict) -> Optional[str]:
        """创建时频图并标记换声点"""
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import librosa.display
            
            fig, ax = plt.subplots(figsize=(14, 6))
            
            # 计算频谱图
            D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
            
            # 显示频谱图
            img = librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='hz',
                                          ax=ax, cmap='magma')
            ax.set_ylim(0, 4000)  # 限制频率范围
            ax.set_title('Spectrogram with Passaggio Detection')
            
            # 叠加音高曲线
            times = np.array(pitch_data['times'])
            f0 = np.array(pitch_data['freq'])
            ax.plot(times, f0, 'g-', linewidth=1.5, alpha=0.8, label='Pitch')
            
            # 标记换声点
            first = result.get('first_passaggio')
            second = result.get('second_passaggio')
            
            colors = ['red', 'orange']
            for idx, (passaggio, label) in enumerate([
                (first, 'First Passaggio'),
                (second, 'Second Passaggio')
            ]):
                if passaggio:
                    pitch_hz = passaggio['pitch_hz']
                    # 找到对应的时间点
                    time_idx = np.argmin(np.abs(f0 - pitch_hz))
                    if time_idx < len(times):
                        ax.axhline(y=pitch_hz, color=colors[idx], linestyle='--',
                                  alpha=0.7, label=f"{label}: {passaggio['pitch_note']}")
                        ax.scatter([times[time_idx]], [pitch_hz], 
                                  color=colors[idx], s=100, zorder=5)
            
            ax.legend(loc='upper right')
            plt.colorbar(img, ax=ax, format='%+2.0f dB')
            
            # 保存
            from pathlib import Path
            output_path = Path(self.output_dir) / 'passaggio_spectrogram.png'
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            return str(output_path)
            
        except ImportError:
            print("matplotlib not available, skipping spectrogram")
            return None
        except Exception as e:
            print(f"Spectrogram creation error: {e}")
            return None
    
    def _create_feature_comparison(self, y: np.ndarray, sr: int,
                                   pitch_data: Dict,
                                   result: Dict) -> Optional[str]:
        """创建特征对比图"""
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            
            f0 = np.array(pitch_data['freq'])
            times = np.array(pitch_data['times'])
            
            # 1. 音高分布直方图
            ax1 = axes[0, 0]
            ax1.hist(f0, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
            
            # 标记换声点
            first = result.get('first_passaggio')
            second = result.get('second_passaggio')
            
            if first:
                ax1.axvline(first['pitch_hz'], color='red', linestyle='--', 
                           linewidth=2, label=f"First: {first['pitch_note']}")
            if second:
                ax1.axvline(second['pitch_hz'], color='orange', linestyle='--',
                           linewidth=2, label=f"Second: {second['pitch_note']}")
            
            ax1.set_xlabel('Frequency (Hz)')
            ax1.set_ylabel('Count')
            ax1.set_title('Pitch Distribution with Passaggi')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 2. 候选点置信度
            ax2 = axes[0, 1]
            candidates = result.get('all_candidates', [])
            if candidates:
                pitches = [c['pitch_hz'] for c in candidates]
                confs = [c['confidence'] for c in candidates]
                types = [c['passaggio_type'] for c in candidates]
                
                colors_map = {'first': 'red', 'second': 'orange', 'unknown': 'gray'}
                colors = [colors_map.get(t, 'gray') for t in types]
                
                ax2.scatter(pitches, confs, c=colors, s=100, alpha=0.7)
                
                for i, c in enumerate(candidates):
                    ax2.annotate(c['pitch_note'], (pitches[i], confs[i]),
                                fontsize=8, ha='center')
                
                ax2.set_xlabel('Frequency (Hz)')
                ax2.set_ylabel('Confidence')
                ax2.set_title('Candidate Confidence by Frequency')
                ax2.set_ylim(0, 1.1)
                ax2.grid(True, alpha=0.3)
            
            # 3. 时间-音高图
            ax3 = axes[1, 0]
            ax3.scatter(times, f0, c=f0, cmap='viridis', alpha=0.5, s=3)
            ax3.set_xlabel('Time (s)')
            ax3.set_ylabel('Frequency (Hz)')
            ax3.set_title('Pitch Over Time')
            
            if first:
                ax3.axhline(y=first['pitch_hz'], color='red', linestyle='--', alpha=0.7)
            if second:
                ax3.axhline(y=second['pitch_hz'], color='orange', linestyle='--', alpha=0.7)
            
            # 4. 统计信息
            ax4 = axes[1, 1]
            ax4.axis('off')
            
            stats_text = f"""
检测统计信息:
================
分析音高bins: {result.get('bins_analyzed', 0)}
候选点总数: {result.get('candidates_total', 0)}

第一换声点:
  位置: {first['pitch_note'] if first else 'N/A'} ({first['pitch_hz'] if first else 'N/A'}Hz)
  置信度: {first['confidence']:.1% if first else 'N/A'}
  
第二换声点:
  位置: {second['pitch_note'] if second else 'N/A'} ({second['pitch_hz'] if second else 'N/A'}Hz)
  置信度: {second['confidence']:.1% if second else 'N/A'}

音高范围:
  最低: {result.get('pitch_range_covered', {}).get('lowest', 'N/A')}
  最高: {result.get('pitch_range_covered', {}).get('highest', 'N/A')}

置信度分布:
  高(>80%): {result.get('confidence_summary', {}).get('high', 0)}
  中(50-80%): {result.get('confidence_summary', {}).get('medium', 0)}
  低(<50%): {result.get('confidence_summary', {}).get('low', 0)}
            """
            
            ax4.text(0.1, 0.9, stats_text, transform=ax4.transAxes,
                    fontsize=10, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
            
            plt.tight_layout()
            
            # 保存
            from pathlib import Path
            output_path = Path(self.output_dir) / 'passaggio_comparison.png'
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close()
            
            return str(output_path)
            
        except ImportError:
            print("matplotlib not available, skipping comparison")
            return None
        except Exception as e:
            print(f"Comparison creation error: {e}")
            return None
    
    def _create_html_report(self, y: np.ndarray, sr: int,
                           pitch_data: Dict,
                           result: Dict,
                           physiological: Optional[Dict],
                           output_files: Dict[str, str]) -> Optional[str]:
        """创建HTML格式报告"""
        try:
            from pathlib import Path
            
            first = result.get('first_passaggio', {})
            second = result.get('second_passaggio', {})
            
            html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>换声点检测报告</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        h1 {{ color: #333; border-bottom: 3px solid #4CAF50; padding-bottom: 10px; }}
        h2 {{ color: #555; margin-top: 30px; }}
        .info-box {{ background: #e3f2fd; padding: 15px; border-radius: 5px; margin: 10px 0; }}
        .passaggio-card {{ background: #fff3e0; padding: 20px; border-radius: 8px; margin: 15px 0; border-left: 5px solid #ff9800; }}
        .passaggio-card.first {{ border-left-color: #f44336; background: #ffebee; }}
        .image-container {{ margin: 20px 0; text-align: center; }}
        .image-container img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 5px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background: #4CAF50; color: white; }}
        tr:hover {{ background: #f5f5f5; }}
        .badge {{ display: inline-block; padding: 5px 10px; border-radius: 12px; font-size: 12px; font-weight: bold; }}
        .badge-high {{ background: #4CAF50; color: white; }}
        .badge-medium {{ background: #FF9800; color: white; }}
        .badge-low {{ background: #f44336; color: white; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🎵 换声点检测报告</h1>
        
        <div class="info-box">
            <strong>检测方法:</strong> {result.get('method', 'N/A')}<br>
            <strong>分析时间:</strong> {len(pitch_data.get('times', [])) * 0.01:.1f}s<br>
            <strong>音高bins数:</strong> {result.get('bins_analyzed', 0)}
        </div>
        
        <h2>📊 检测结果</h2>
        
        <div class="passaggio-card first">
            <h3>第一换声点 (胸声→混声)</h3>
            <table>
                <tr><th>属性</th><th>值</th></tr>
                <tr><td>音名</td><td>{first.get('pitch_note', 'N/A') if first else 'N/A'}</td></tr>
                <tr><td>频率</td><td>{first.get('pitch_hz', 'N/A') if first else 'N/A'} Hz</td></tr>
                <tr><td>置信度</td><td>{first.get('confidence', 0):.1% if first else 'N/A'} <span class="badge {'badge-high' if first and first.get('confidence', 0) > 0.7 else 'badge-medium' if first and first.get('confidence', 0) > 0.5 else 'badge-low'}">{'高' if first and first.get('confidence', 0) > 0.7 else '中' if first and first.get('confidence', 0) > 0.5 else '低'}</span></td></tr>
                <tr><td>在理论范围</td><td>{'是' if first and first.get('in_theoretical_range') else '否' if first else 'N/A'}</td></tr>
                <tr><td>变化的特征</td><td>{', '.join(first.get('features_changed', [])[:5]) if first else 'N/A'}</td></tr>
            </table>
        </div>
        
        <div class="passaggio-card">
            <h3>第二换声点 (混声→头声)</h3>
            <table>
                <tr><th>属性</th><th>值</th></tr>
                <tr><td>音名</td><td>{second.get('pitch_note', 'N/A') if second else 'N/A'}</td></tr>
                <tr><td>频率</td><td>{second.get('pitch_hz', 'N/A') if second else 'N/A'} Hz</td></tr>
                <tr><td>置信度</td><td>{second.get('confidence', 0):.1% if second else 'N/A'} <span class="badge {'badge-high' if second and second.get('confidence', 0) > 0.7 else 'badge-medium' if second and second.get('confidence', 0) > 0.5 else 'badge-low'}">{'高' if second and second.get('confidence', 0) > 0.7 else '中' if second and second.get('confidence', 0) > 0.5 else '低'}</span></td></tr>
                <tr><td>在理论范围</td><td>{'是' if second and second.get('in_theoretical_range') else '否' if second else 'N/A'}</td></tr>
                <tr><td>变化的特征</td><td>{', '.join(second.get('features_changed', [])[:5]) if second else 'N/A'}</td></tr>
            </table>
        </div>
        
        <h2>📈 可视化图表</h2>
"""
            
            # 添加图片
            if 'heatmap' in output_files:
                html_content += f'''
        <div class="image-container">
            <h3>音高-特征热力图</h3>
            <img src="{Path(output_files['heatmap']).name}" alt="Heatmap">
        </div>
'''
            
            if 'spectrogram' in output_files:
                html_content += f'''
        <div class="image-container">
            <h3>时频图与换声点</h3>
            <img src="{Path(output_files['spectrogram']).name}" alt="Spectrogram">
        </div>
'''
            
            if 'comparison' in output_files:
                html_content += f'''
        <div class="image-container">
            <h3>特征对比分析</h3>
            <img src="{Path(output_files['comparison']).name}" alt="Comparison">
        </div>
'''
            
            # 评估文本
            html_content += f'''
        <h2>📝 评估</h2>
        <div class="info-box">
            {result.get('assessment', 'N/A')}
        </div>
    </div>
</body>
</html>
'''
            
            # 保存
            output_path = Path(self.output_dir) / 'passaggio_report.html'
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            
            return str(output_path)
            
        except Exception as e:
            print(f"HTML report creation error: {e}")
            return None


# 更新便捷函数支持可视化
def detect_and_visualize(y: np.ndarray, sr: int,
                        pitch_data: Dict,
                        physiological: Optional[Dict] = None,
                        output_dir: str = None,
                        use_phase3: bool = True) -> Dict:
    """
    检测换声点并生成可视化报告
    
    Args:
        output_dir: 可视化输出目录
        
    Returns:
            包含检测结果和可视化文件路径的字典
    """
    # 检测
    result = detect_passaggio(y, sr, pitch_data, physiological, use_phase3)
    
    # 可视化
    if output_dir:
        from pathlib import Path
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        visualizer = PassaggioVisualizer(output_dir)
        viz_files = visualizer.create_visualization(y, sr, pitch_data, result, physiological)
        
        result['visualization_files'] = viz_files
    
    return result
