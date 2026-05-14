"""
音色分析：MFCC特征提取 + 声部分类 + 相似度对比 + 增强特征
修复：使用音高而非频谱质心判断声部（但生理声部判定已移至audio_processor）
增强：提供更多特征供生理声部分析
"""
import librosa
import numpy as np
import json
from pathlib import Path
from scipy.spatial.distance import cosine
from config import SAMPLE_RATE, TIMBRE_DB, N_FFT, HOP_LENGTH, N_MFCC


class TimbreAnalyzer:
    def __init__(self):
        self.db_path = TIMBRE_DB
        self.db = self._load_db()
    
    def _load_db(self):
        if self.db_path.exists():
            with open(self.db_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {"profiles": {}}
    
    def save_db(self):
        with open(self.db_path, 'w', encoding='utf-8') as f:
            json.dump(self.db, f, ensure_ascii=False, indent=2)
    
    def extract(self, y, sr=SAMPLE_RATE, label=None, mean_pitch=None):
        """
        提取增强版音色特征（42维+）
        
        Args:
            y: 音频信号
            sr: 采样率
            label: 歌手标签（用于保存到数据库）
            mean_pitch: 平均音高（辅助声部判断，但生理声部主要靠音色）
        """
        try:
            features = {}
            
            # 检查输入
            if y is None or len(y) == 0:
                print("    ERROR: Empty audio in timbre extract")
                return self._empty_features()
            
            # === 基础频谱特征 ===
            # 频谱质心（亮度）
            centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
            features['centroid'] = float(np.mean(centroid))
            
            # 频谱带宽（丰富度）
            bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
            features['bandwidth'] = float(np.mean(bandwidth))
            
            # 频谱滚降（低频能量占比）
            rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
            features['rolloff'] = float(np.mean(rolloff))
            
            # 过零率（清浊度）
            zcr = librosa.feature.zero_crossing_rate(y, hop_length=HOP_LENGTH)
            features['zcr'] = float(np.mean(zcr))
            
            # 频谱平坦度（接近1=噪声，接近0=纯音）
            flatness = librosa.feature.spectral_flatness(y=y, n_fft=N_FFT, hop_length=HOP_LENGTH)
            features['flatness'] = float(np.mean(flatness))
            
            # 频谱对比度（频谱峰值与谷值的差）
            contrast = librosa.feature.spectral_contrast(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)
            for i in range(contrast.shape[0]):
                features[f'contrast_{i}'] = float(np.mean(contrast[i]))
            
            # === MFCC特征（音色指纹）===
            mfccs = librosa.feature.mfcc(
                y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH
            )
            
            for i in range(N_MFCC):
                features[f'mfcc_{i}_mean'] = float(np.mean(mfccs[i]))
                features[f'mfcc_{i}_std'] = float(np.std(mfccs[i]))
                # 增加偏度和峰度，描述分布形状
                features[f'mfcc_{i}_skew'] = float(self._safe_skew(mfccs[i]))
                features[f'mfcc_{i}_kurt'] = float(self._safe_kurtosis(mfccs[i]))
            
            # === 新增：Delta MFCC（动态特征）===
            mfcc_delta = librosa.feature.delta(mfccs)
            for i in range(min(6, N_MFCC)):
                features[f'mfcc_{i}_delta_mean'] = float(np.mean(np.abs(mfcc_delta[i])))
            
            # === 新增：共振峰相关特征 ===
            # 使用LPC估计共振峰
            try:
                lpc_order = 16
                lpc_coeffs = librosa.lpc(y, order=lpc_order)
                features['lpc_1'] = float(lpc_coeffs[1]) if len(lpc_coeffs) > 1 else 0
                features['lpc_2'] = float(lpc_coeffs[2]) if len(lpc_coeffs) > 2 else 0
            except:
                features['lpc_1'] = 0
                features['lpc_2'] = 0
            
            # === 新增：谐波特征 ===
            if mean_pitch and mean_pitch > 0:
                harmonic_features = self._extract_harmonic_features(y, sr, mean_pitch)
                features.update(harmonic_features)
            else:
                features['harmonic_tilt'] = 0
                features['harmonic_deviation'] = 0
            
            # === 声部判断（辅助参考，向后兼容）===
            features['voice_type'] = self._classify_by_pitch(mean_pitch)
            
            # 保存到数据库
            if label:
                vec = self._to_vector(features)
                self.db['profiles'][label] = {
                    'features': features, 
                    'vector': vec.tolist(),
                    'mean_pitch': mean_pitch
                }
                self.save_db()
            
            return features
            
        except Exception as e:
            print(f"    ERROR in timbre extract: {e}")
            import traceback
            traceback.print_exc()
            return self._empty_features()
    
    def _empty_features(self):
        """返回空特征结构"""
        features = {
            'centroid': 0, 'bandwidth': 0, 'rolloff': 0, 'zcr': 0, 'flatness': 0,
            'lpc_1': 0, 'lpc_2': 0, 'harmonic_tilt': 0, 'harmonic_deviation': 0,
            'voice_type': 'Unknown/未知'
        }
        for i in range(N_MFCC):
            features[f'mfcc_{i}_mean'] = 0
            features[f'mfcc_{i}_std'] = 0
            features[f'mfcc_{i}_skew'] = 0
            features[f'mfcc_{i}_kurt'] = 0
        for i in range(min(6, N_MFCC)):
            features[f'mfcc_{i}_delta_mean'] = 0
        for i in range(7):  # contrast通常7维
            features[f'contrast_{i}'] = 0
        return features
    
    def _safe_skew(self, data):
        """安全计算偏度"""
        if len(data) < 3 or np.std(data) == 0:
            return 0
        from scipy.stats import skew
        return skew(data)
    
    def _safe_kurtosis(self, data):
        """安全计算峰度"""
        if len(data) < 4 or np.std(data) == 0:
            return 0
        from scipy.stats import kurtosis
        return kurtosis(data)
    
    def _extract_harmonic_features(self, y, sr, f0):
        """提取谐波相关特征"""
        features = {}
        
        try:
            spec = np.abs(librosa.stft(y, n_fft=2048))
            freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
            
            harmonic_energies = []
            for i in range(1, 6):
                harmonic_freq = f0 * i
                idx = np.argmin(np.abs(freqs - harmonic_freq))
                energy = np.mean(spec[max(0, idx-1):min(len(freqs), idx+2), :])
                harmonic_energies.append(energy)
            
            if len(harmonic_energies) >= 3 and harmonic_energies[0] > 0:
                log_energies = np.log(np.array(harmonic_energies) + 1e-10)
                x = np.arange(len(log_energies))
                slope = np.polyfit(x, log_energies, 1)[0]
                features['harmonic_tilt'] = float(slope)
                features['harmonic_deviation'] = float(np.std(log_energies))
            else:
                features['harmonic_tilt'] = 0
                features['harmonic_deviation'] = 0
            
            if harmonic_energies[0] > 0:
                features['f0_to_h1_ratio'] = float(harmonic_energies[0] / (harmonic_energies[1] + 1e-10))
            else:
                features['f0_to_h1_ratio'] = 0
                
        except Exception as e:
            print(f"    ERROR in harmonic features: {e}")
            features['harmonic_tilt'] = 0
            features['harmonic_deviation'] = 0
            features['f0_to_h1_ratio'] = 0
        
        return features
    
    def _classify_by_pitch(self, mean_pitch):
        """
        基于音高的快速判断（向后兼容）
        注意：这只是演唱音高，不是生理声部！
        """
        if not mean_pitch or mean_pitch <= 0:
            return "Unknown/未知"
        
        if mean_pitch < 130:
            return "Bass-range/低音区演唱"
        elif mean_pitch < 180:
            return "Baritone-range/中音区演唱"
        elif mean_pitch < 220:
            return "Tenor-range/高音区演唱"
        elif mean_pitch < 300:
            return "Alto-range/女中音区演唱"
        else:
            return "Soprano-range/女高音区演唱"
    
    def _to_vector(self, f):
        """特征字典转向量（用于相似度对比）"""
        keys = [k for k in sorted(f.keys()) 
                if isinstance(f[k], (int, float)) and not k.startswith('voice_type')]
        return np.array([f[k] for k in keys])
    
    def compare(self, name1, name2=None, features2=None):
        """
        余弦相似度对比
        
        Args:
            name1: 数据库中的歌手名
            name2: 数据库中的另一个歌手名
            features2: 或直接传入特征字典
        """
        if name1 not in self.db['profiles']:
            return None
        
        v1 = np.array(self.db['profiles'][name1]['vector'])
        
        if name2:
            if name2 not in self.db['profiles']:
                return None
            v2 = np.array(self.db['profiles'][name2]['vector'])
        elif features2:
            v2 = self._to_vector(features2)
        else:
            return None
        
        sim = 1 - cosine(v1, v2)
        euclidean_dist = np.linalg.norm(v1 - v2) / np.sqrt(len(v1))
        
        return {
            'similarity': float(sim),
            'percent': float(sim * 100),
            'euclidean_distance': float(euclidean_dist),
            'match_level': '极高' if sim > 0.95 else '高' if sim > 0.85 else '中等' if sim > 0.7 else '低'
        }
    
    def analyze_similarity_detailed(self, name1, name2):
        """
        详细分析两个歌手的相似性（按特征维度）
        """
        if name1 not in self.db['profiles'] or name2 not in self.db['profiles']:
            return None
        
        f1 = self.db['profiles'][name1]['features']
        f2 = self.db['profiles'][name2]['features']
        
        categories = {
            '亮度相关': ['centroid', 'rolloff', 'contrast_0', 'contrast_1'],
            '丰富度': ['bandwidth', 'flatness', 'zcr'],
            '低频特征': ['mfcc_0_mean', 'mfcc_1_mean', 'mfcc_2_mean'],
            '中频特征': ['mfcc_3_mean', 'mfcc_4_mean', 'mfcc_5_mean'],
            '高频特征': ['mfcc_6_mean', 'mfcc_7_mean', 'mfcc_8_mean'],
            '动态特征': ['mfcc_0_delta_mean', 'mfcc_1_delta_mean']
        }
        
        results = {}
        for cat_name, keys in categories.items():
            similarities = []
            for k in keys:
                if k in f1 and k in f2:
                    v1, v2 = f1[k], f2[k]
                    if abs(v1) > 0.001 or abs(v2) > 0.001:
                        sim = 1 - abs(v1 - v2) / (abs(v1) + abs(v2) + 0.001)
                        similarities.append(sim)
            
            if similarities:
                results[cat_name] = {
                    'average_similarity': float(np.mean(similarities)),
                    'level': '相似' if np.mean(similarities) > 0.8 else '有差异'
                }
        
        return results


timbre_analyzer = TimbreAnalyzer()
