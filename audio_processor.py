"""
核心处理流程：分离 → 升降调 → 音准/音色/技术分析
修复：维度处理、分段重叠算法、分轨输出、分析数据为空问题
增强：生理声部分类、自然音域估计、演唱匹配度、演唱技术分析（颤音/混声/气息等）
增强2：基于音色变化的换声点检测
说话声校准：可选模块
"""
import torch
import torchaudio
import librosa
import soundfile as sf
import numpy as np
from pathlib import Path
import json
import sys
import warnings
import traceback

# 修复 Windows asyncio 警告
if sys.platform == 'win32':
    import asyncio
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

# 忽略 torch 的 flash attention 警告
warnings.filterwarnings('ignore', message='.*flash attention.*')
warnings.filterwarnings('ignore', category=UserWarning)

from scipy.stats import gaussian_kde
from config import (INPUT_DIR, OUTPUT_DIR, TEMP_DIR, DEVICE, 
                    SEGMENT_SECONDS, OVERLAP_RATIO, SAMPLE_RATE, N_FFT, HOP_LENGTH)
from model_manager import models
from timbre_analyzer import timbre_analyzer
from passaggio_detector import (
    detect_passaggio, MultiSongValidator, validate_multi_song,
    detect_and_visualize, AdaptiveParameterOptimizer, PassaggioVisualizer
)


class AudioProcessor:
    def __init__(self):
        self.device = DEVICE
        # 声部判定阈值（修复：更精确的性别判定边界）
        # 正常男声 F1: 400-700Hz, 女声 F1: 700-1000Hz
        # 男声质心: 800-2000Hz, 女声质心: 1500-3000Hz
        self.voice_type_thresholds = {
            'f1': {'male_max': 680, 'female_min': 720},  # 修复：缩小模糊区域
            'centroid': {'male_max': 2100, 'female_min': 2300},  # 修复：调整质心阈值
            'mfcc1': {'bass_min': 120, 'tenor_max': 40}
        }
        
    def process(self, filename, shift=0, analyze=True, singer=None, 
                save_stems=False, speech_sample=None):
        """
        完整处理管道
        """
        input_path = INPUT_DIR / filename
        base = Path(filename).stem
        
        print(f"\nProcessing: {filename}")
        
        # 1. 人声分离
        print("[1/4] Separating vocals...")
        try:
            if save_stems:
                stems = self._separate_with_stems(input_path)
                voc = stems['vocals']
                acc = stems['accompaniment']
                sr = stems['sr']
                for stem_name, audio in stems.items():
                    if stem_name not in ['sr', 'accompaniment']:
                        stem_path = OUTPUT_DIR / f"{base}_{stem_name}.wav"
                        self._save(audio, sr, stem_path)
                        print(f"  Saved stem: {stem_name}")
            else:
                voc, acc, sr = self._separate(input_path)
            
            print(f"  Separation complete: vocals shape={voc.shape if hasattr(voc, 'shape') else 'N/A'}, sr={sr}")
        except Exception as e:
            print(f"  ERROR in separation: {e}")
            traceback.print_exc()
            return {"error": f"Separation failed: {str(e)}"}
        
        # 保存人声和伴奏
        try:
            voc_path = OUTPUT_DIR / f"{base}_vocals.wav"
            acc_path = OUTPUT_DIR / f"{base}_accomp.wav"
            self._save(voc, sr, voc_path)
            self._save(acc, sr, acc_path)
            print(f"  Saved: vocals -> {voc_path}, accompaniment -> {acc_path}")
        except Exception as e:
            print(f"  ERROR saving separated audio: {e}")
            traceback.print_exc()
        
        # 2. 升降调
        shifted_path = None
        if shift != 0:
            print(f"[2/4] Pitch shift {shift:+d} semitones...")
            try:
                acc_np = acc.cpu().numpy() if torch.is_tensor(acc) else acc
                shifted = librosa.effects.pitch_shift(acc_np, sr=sr, n_steps=shift)
                shifted_path = OUTPUT_DIR / f"{base}_accomp_{shift:+d}st.wav"
                self._save(shifted, sr, shifted_path)
                print(f"  Saved shifted: {shifted_path}")
            except Exception as e:
                print(f"  ERROR in pitch shift: {e}")
                traceback.print_exc()
        else:
            print("[2/4] Pitch shift skipped (shift=0)")
        
        # 3. 分析
        pitch_data = None
        timbre_data = None
        tech_data = None
        physiological = None
        
        if analyze:
            print("[3/4] Analyzing pitch and timbre...")
            try:
                # 音高检测
                print("  Detecting pitch...")
                pitch_data = self._analyze_pitch(voc, sr)
                if pitch_data:
                    print(f"  Pitch: mean={pitch_data.get('mean_freq', 0):.1f}Hz, "
                          f"stability={pitch_data.get('stability', 0):.1f}%, "
                          f"valid_frames={len([f for f in pitch_data.get('freq', []) if f > 0])}")
                else:
                    print("  WARNING: Pitch detection returned None")
                    pitch_data = {
                        'times': [], 'freq': [], 'conf': [],
                        'mean_freq': 0, 'stability': 0, 'min_freq': 0, 'max_freq': 0
                    }
                
                # 保存临时文件用于音色分析
                temp_path = TEMP_DIR / f"{base}_temp.wav"
                print(f"  Saving temp file: {temp_path}")
                self._save(voc, sr, temp_path)
                
                # 检查临时文件
                if not temp_path.exists():
                    print(f"  ERROR: Temp file not created!")
                    timbre_data = None
                elif temp_path.stat().st_size < 1000:
                    print(f"  ERROR: Temp file too small ({temp_path.stat().st_size} bytes)")
                    timbre_data = None
                else:
                    print(f"  Temp file size: {temp_path.stat().st_size} bytes")
                    
                    # 加载音频
                    try:
                        y, loaded_sr = librosa.load(temp_path, sr=SAMPLE_RATE)
                        print(f"  Loaded: shape={y.shape}, duration={len(y)/loaded_sr:.2f}s, "
                              f"range=[{y.min():.4f}, {y.max():.4f}]")
                        
                        if len(y) == 0:
                            print("  ERROR: Loaded audio is empty!")
                            timbre_data = None
                        else:
                            # 音色分析
                            mean_pitch = pitch_data.get('mean_freq', 0) if pitch_data else 0
                            print(f"  Extracting timbre (mean_pitch={mean_pitch:.1f}Hz)...")
                            timbre_data = timbre_analyzer.extract(y, label=singer, mean_pitch=mean_pitch)
                            
                            if timbre_data:
                                print(f"  Timbre: centroid={timbre_data.get('centroid', 0):.0f}Hz, "
                                      f"features={len(timbre_data)}")
                                
                                # 生理声部分类
                                print("  Classifying physiological voice type...")
                                physiological = self._classify_physiological_voice(timbre_data, mean_pitch)
                                print(f"  Voice type: {physiological.get('voice_type', 'Unknown')} "
                                      f"(confidence: {physiological.get('confidence', 'low')})")
                                
                                # 说话声校准
                                if speech_sample:
                                    print("  [3.5/4] Calibrating with speech sample...")
                                    try:
                                        speech_calibration = self._calibrate_with_speech(speech_sample)
                                        if speech_calibration:
                                            physiological = self._merge_calibration(physiological, speech_calibration)
                                            print(f"  Calibrated with speech: {physiological.get('calibration_note', '')}")
                                        else:
                                            print("  Speech calibration failed, using singing analysis")
                                    except Exception as e:
                                        print(f"  ERROR in speech calibration: {e}")
                                        traceback.print_exc()
                                
                                # 演唱技术分析（传入y用于音色变化分析）
                                print("[4/4] Analyzing singing technique...")
                                tech_data = self._analyze_singing_technique(y, sr, pitch_data, timbre_data, physiological)
                                print(f"  Technique analysis complete")
                                
                            else:
                                print("  ERROR: Timbre extraction returned None")
                                physiological = None
                                tech_data = None
                                
                    except Exception as e:
                        print(f"  ERROR loading/analyzing temp audio: {e}")
                        traceback.print_exc()
                        timbre_data = None
                        physiological = None
                        tech_data = None
                
                # 清理临时文件
                if temp_path.exists():
                    temp_path.unlink(missing_ok=True)
                    print("  Temp file cleaned up")
                    
            except Exception as e:
                print(f"  ERROR in analysis: {e}")
                traceback.print_exc()
                pitch_data = pitch_data or {'times': [], 'freq': [], 'conf': [], 'mean_freq': 0, 'stability': 0, 'min_freq': 0, 'max_freq': 0}
                timbre_data = None
                physiological = None
                tech_data = None
        else:
            print("[3/4] Analysis skipped (analyze=False)")
        
        # 卸载模型
        try:
            models.unload_all()
            print("GPU memory cleared")
        except Exception as e:
            print(f"WARNING: Error clearing GPU memory: {e}")
        
        # 生成报告
        print("Generating report...")
        try:
            report = self._generate_enhanced_report(
                input_path, voc_path, acc_path, shifted_path,
                pitch_data, timbre_data, physiological, tech_data, sr
            )
            print(f"Report generated with keys: {list(report.keys())}")
        except Exception as e:
            print(f"ERROR generating report: {e}")
            traceback.print_exc()
            report = {
                "error": f"Report generation failed: {str(e)}",
                "基本信息": {"输入文件": str(input_path), "采样率": sr}
            }
        
        # 保存报告
        try:
            report_path = OUTPUT_DIR / f"{base}_report.json"
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(report, f, ensure_ascii=False, indent=2)
            print(f"Report saved: {report_path}")
        except Exception as e:
            print(f"ERROR saving report: {e}")
            traceback.print_exc()
        
        return report
    
    def _separate(self, path):
        """GPU人声分离，长音频分段处理"""
        from demucs.apply import apply_model
        
        print(f"  Loading audio: {path}")
        wav, sr = torchaudio.load(path)
        print(f"  Loaded: shape={wav.shape}, sr={sr}")
        
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
            print(f"  Converted to stereo: {wav.shape}")
        
        wav = wav.to(self.device)
        duration = wav.shape[-1] / sr
        print(f"  Duration: {duration:.2f}s")
        
        if duration <= SEGMENT_SECONDS:
            print("  Processing in one segment...")
            model = models.get_demucs()
            with torch.cuda.amp.autocast():
                sources = apply_model(model, wav[None], split=True)
            sources = sources.cpu()
            torch.cuda.empty_cache()
            
            acc = sources[0, :3].sum(dim=0)
            voc = sources[0, 3]
            print(f"  Separation complete: vocals shape={voc.shape}, acc shape={acc.shape}")
            return voc, acc, sr
        
        print(f"  Processing in segments (>{SEGMENT_SECONDS}s)...")
        return self._separate_long(wav, sr)
    
    def _separate_long(self, wav, sr):
        """分段分离+重叠相加（修复版）"""
        from demucs.apply import apply_model
        
        model = models.get_demucs()
        seg_samples = int(SEGMENT_SECONDS * sr)
        overlap = int(seg_samples * OVERLAP_RATIO)
        hop = seg_samples - overlap
        
        total_samples = wav.shape[-1]
        is_stereo = wav.shape[0] == 2
        
        print(f"  Segment config: samples={seg_samples}, overlap={overlap}, hop={hop}")
        print(f"  Total samples: {total_samples}, stereo={is_stereo}")
        
        if is_stereo:
            output = torch.zeros(4, 2, total_samples)
        else:
            output = torch.zeros(4, total_samples)
        
        fade_in = torch.linspace(0, 1, overlap)
        fade_out = torch.linspace(1, 0, overlap)
        
        segment_count = 0
        
        for i, start in enumerate(range(0, total_samples, hop)):
            end = min(start + seg_samples, total_samples)
            actual_len = end - start
            
            if actual_len < sr // 2:
                print(f"    Segment {i+1}: too short ({actual_len}), skipping")
                continue
            
            seg = wav[:, start:end]
            if actual_len < seg_samples:
                seg_input = torch.nn.functional.pad(seg, (0, seg_samples - actual_len))
            else:
                seg_input = seg
            
            with torch.cuda.amp.autocast():
                sources = apply_model(model, seg_input[None], split=True)
            
            sources = sources.cpu()[0, :, :, :actual_len]
            
            for s in range(4):
                if is_stereo:
                    if i > 0 and overlap > 0:
                        actual_overlap = min(overlap, actual_len, total_samples - start)
                        if actual_overlap > 0:
                            w_out = fade_out[:actual_overlap].unsqueeze(0)
                            w_in = fade_in[:actual_overlap].unsqueeze(0)
                            output[s, :, start:start+actual_overlap] *= w_out
                            output[s, :, start:start+actual_overlap] += sources[s, :, :actual_overlap] * w_in
                            if actual_len > actual_overlap:
                                output[s, :, start+actual_overlap:end] = sources[s, :, actual_overlap:]
                        else:
                            output[s, :, start:end] = sources[s]
                    else:
                        output[s, :, start:end] = sources[s]
                else:
                    if i > 0 and overlap > 0:
                        actual_overlap = min(overlap, actual_len, total_samples - start)
                        if actual_overlap > 0:
                            w_out = fade_out[:actual_overlap]
                            w_in = fade_in[:actual_overlap]
                            output[s, start:start+actual_overlap] *= w_out
                            output[s, start:start+actual_overlap] += sources[s, :actual_overlap] * w_in
                            if actual_len > actual_overlap:
                                output[s, start+actual_overlap:end] = sources[s, actual_overlap:]
                        else:
                            output[s, start:end] = sources[s]
                    else:
                        output[s, start:end] = sources[s]
            
            segment_count += 1
            torch.cuda.empty_cache()
            print(f"    Segment {segment_count}: {start/sr:.1f}s-{end/sr:.1f}s done")
        
        acc = output[:3].sum(dim=0)
        voc = output[3]
        print(f"  Merged: vocals shape={voc.shape}, acc shape={acc.shape}")
        return voc, acc, sr
    
    def _separate_with_stems(self, path):
        """分离并返回所有轨道"""
        wav, sr = torchaudio.load(path)
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        wav = wav.to(self.device)
        
        duration = wav.shape[-1] / sr
        
        if duration <= SEGMENT_SECONDS:
            from demucs.apply import apply_model
            model = models.get_demucs()
            with torch.cuda.amp.autocast():
                sources = apply_model(model, wav[None], split=True)
            sources = sources.cpu()[0]
            
            return {
                'drums': sources[0],
                'bass': sources[1],
                'other': sources[2],
                'vocals': sources[3],
                'accompaniment': sources[:3].sum(dim=0),
                'sr': sr
            }
        
        return self._separate_long_with_stems(wav, sr)
    
    def _separate_long_with_stems(self, wav, sr):
        """分段分离，返回所有轨道"""
        from demucs.apply import apply_model
        
        model = models.get_demucs()
        seg_samples = int(SEGMENT_SECONDS * sr)
        overlap = int(seg_samples * OVERLAP_RATIO)
        hop = seg_samples - overlap
        
        total_samples = wav.shape[-1]
        is_stereo = wav.shape[0] == 2
        
        if is_stereo:
            output = torch.zeros(4, 2, total_samples)
        else:
            output = torch.zeros(4, total_samples)
        
        fade_in = torch.linspace(0, 1, overlap)
        fade_out = torch.linspace(1, 0, overlap)
        
        for i, start in enumerate(range(0, total_samples, hop)):
            end = min(start + seg_samples, total_samples)
            actual_len = end - start
            
            if actual_len < sr // 2:
                continue
            
            seg = wav[:, start:end]
            if actual_len < seg_samples:
                seg_input = torch.nn.functional.pad(seg, (0, seg_samples - actual_len))
            else:
                seg_input = seg
            
            with torch.cuda.amp.autocast():
                sources = apply_model(model, seg_input[None], split=True)
            
            sources = sources.cpu()[0, :, :, :actual_len]
            
            for s in range(4):
                if is_stereo:
                    if i > 0 and overlap > 0:
                        actual_overlap = min(overlap, actual_len, total_samples - start)
                        if actual_overlap > 0:
                            w_out = fade_out[:actual_overlap].unsqueeze(0)
                            w_in = fade_in[:actual_overlap].unsqueeze(0)
                            output[s, :, start:start+actual_overlap] *= w_out
                            output[s, :, start:start+actual_overlap] += sources[s, :, :actual_overlap] * w_in
                            if actual_len > actual_overlap:
                                output[s, :, start+actual_overlap:end] = sources[s, :, actual_overlap:]
                        else:
                            output[s, :, start:end] = sources[s]
                    else:
                        output[s, :, start:end] = sources[s]
                else:
                    if i > 0 and overlap > 0:
                        actual_overlap = min(overlap, actual_len, total_samples - start)
                        if actual_overlap > 0:
                            w_out = fade_out[:actual_overlap]
                            w_in = fade_in[:actual_overlap]
                            output[s, start:start+actual_overlap] *= w_out
                            output[s, start:start+actual_overlap] += sources[s, :actual_overlap] * w_in
                            if actual_len > actual_overlap:
                                output[s, start+actual_overlap:end] = sources[s, actual_overlap:]
                        else:
                            output[s, start:end] = sources[s]
                    else:
                        output[s, start:end] = sources[s]
            
            torch.cuda.empty_cache()
        
        return {
            'drums': output[0],
            'bass': output[1],
            'other': output[2],
            'vocals': output[3],
            'accompaniment': output[:3].sum(dim=0),
            'sr': sr
        }
    
    def _classify_physiological_voice(self, timbre_data, mean_pitch=0):
        """基于纯音色特征判定生理声部（修复：增加演唱音高辅助）"""
        if not timbre_data:
            print("    WARNING: No timbre data for voice classification")
            return {
                'gender': 'unknown',
                'voice_type': 'Unknown/未知',
                'description': '无音色数据',
                'features': {},
                'comfortable_range_hz': (100, 400),
                'comfortable_range_musical': {'low': 'G2', 'high': 'G4', 'center': 'C3'},
                'passaggio_points': ['Unknown', 'Unknown'],
                'timbre_consistency': 0,
                'confidence': 'low'
            }
        
        centroid = timbre_data.get('centroid', 0)
        bandwidth = timbre_data.get('bandwidth', 0)
        rolloff = timbre_data.get('rolloff', 0)
        mfcc1 = timbre_data.get('mfcc_1_mean', 0)
        mfcc2 = timbre_data.get('mfcc_2_mean', 0)
        mfcc3 = timbre_data.get('mfcc_3_mean', 0)
        zcr = timbre_data.get('zcr', 0)
        
        f1_estimate = self._estimate_formant_f1(timbre_data)
        f2_estimate = self._estimate_formant_f2(timbre_data)
        high_freq_ratio = self._estimate_high_freq_ratio(timbre_data)
        
        features = {
            'f1': f1_estimate,
            'f2': f2_estimate,
            'centroid': centroid,
            'mfcc1': mfcc1,
            'bandwidth': bandwidth,
            'high_freq_ratio': high_freq_ratio,
            'mean_pitch': mean_pitch
        }
        
        # 修复：使用演唱音高作为辅助参考（非常重要的线索）
        # 男声演唱音高通常 < 350Hz (极少数男高音可达400Hz)
        # 女声演唱音高通常 > 180Hz (女低音可能低至150Hz)
        pitch_hint = 'unknown'
        if mean_pitch > 0:
            if mean_pitch < 160:
                pitch_hint = 'likely_male'  # 很可能是男声
            elif mean_pitch < 210:
                pitch_hint = 'male_tenor_or_low_female'  # 可能是男高音或女低音
            elif mean_pitch < 280:
                pitch_hint = 'likely_female'  # 很可能是女声
            else:
                pitch_hint = 'very_likely_female'  # 极大概率女声
        
        # 修复：改进的性别判定逻辑
        # 先计算原始得分（不依赖阈值）
        
        # 男性特征得分（基于生理特征，而非音高）
        male_timbre_score = 0
        if mfcc1 > 50:  # 低频能量强（男声特征）
            male_timbre_score += 3
        if centroid < 1800:  # 频谱偏暗（男声特征）
            male_timbre_score += 3
        if f1_estimate < 650:  # F1偏低（男声第一共振峰通常400-700）
            male_timbre_score += 2
        if rolloff < 1800:  # 低频能量占比高
            male_timbre_score += 1
        if bandwidth < 1400:  # 带宽较窄
            male_timbre_score += 1
        if zcr < 0.08:  # 过零率低（浊音更多）
            male_timbre_score += 1
            
        # 女性特征得分
        female_timbre_score = 0
        if mfcc1 < 35:  # 低频能量弱
            female_timbre_score += 3
        if centroid > 2200:  # 频谱偏亮
            female_timbre_score += 3
        if f1_estimate > 750:  # F1偏高（女声第一共振峰通常700-1000）
            female_timbre_score += 2
        if rolloff > 2200:  # 高频能量占比高
            female_timbre_score += 1
        if high_freq_ratio > 0.25:  # 高频成分多
            female_timbre_score += 1
        if zcr > 0.12:  # 过零率高
            female_timbre_score += 1
        
        # 结合演唱音高调整得分
        # 注意：音高只是参考，不能决定生理性别（男高音可以唱得很高）
        if pitch_hint == 'likely_male':
            male_timbre_score += 2  # 低音演唱增加男声可能性
        elif pitch_hint == 'very_likely_female':
            female_timbre_score += 2  # 很高音演唱增加女声可能性
        elif pitch_hint == 'male_tenor_or_low_female':
            # 模糊区域，根据音色特征决定
            pass
        
        # 判定性别（基于得分差）
        score_diff = male_timbre_score - female_timbre_score
        
        if score_diff >= 3:  # 明确男声特征
            gender = 'male'
            confidence = 'high'
        elif score_diff <= -3:  # 明确女声特征
            gender = 'female'
            confidence = 'high'
        elif score_diff > 0:  # 偏向男声但不明确
            gender = 'male'
            confidence = 'medium'
        elif score_diff < 0:  # 偏向女声但不明确
            gender = 'female'
            confidence = 'medium'
        else:  # score_diff == 0，完全模糊
            # 最后 fallback：用音高判断（虽然不完美，但总比uncertain好）
            if pitch_hint in ['likely_male', 'male_tenor_or_low_female']:
                gender = 'male'
                confidence = 'low'
            else:
                gender = 'female'
                confidence = 'low'
        
        # 声部细分
        if gender == 'male':
            # 男声声部：基于MFCC1（低频能量）和F1
            if mfcc1 > 80 and f1_estimate < 580:
                voice_type = 'Bass/男低音'
                description = '声带长而厚，低频泛音极强，胸腔共鸣主导'
                comfortable_center = 130
                passaggio = ['D3-E3 (~147-165Hz)', 'G3-A3 (~196-220Hz)']
                comfortable_range_hz = (82, 262)
            elif mfcc1 < 40 or (mfcc1 < 60 and f1_estimate > 600):
                voice_type = 'Tenor/男高音'
                description = '声带较短，音色明亮，头腔共鸣易开发'
                comfortable_center = 196
                passaggio = ['A3-B3 (~220-247Hz)', 'E4-F4 (~330-349Hz)']
                comfortable_range_hz = (130, 349)
            else:
                voice_type = 'Baritone/男中音'
                description = '声带中等，音色温暖饱满，胸腔+口咽共鸣平衡'
                comfortable_center = 165
                passaggio = ['E3-F3 (~165-175Hz)', 'B3-C4 (~247-262Hz)']
                comfortable_range_hz = (98, 294)
                
        else:  # female
            # 女声声部：基于高频特征
            if centroid > 3000 or high_freq_ratio > 0.35:
                voice_type = 'Soprano/女高音'
                description = '声带短而薄，高频泛音丰富，头腔共鸣主导'
                comfortable_center = 349
                passaggio = ['B3-C#4 (~247-277Hz)', 'F4-G4 (~349-392Hz)']
                comfortable_range_hz = (220, 523)
            else:
                voice_type = 'Alto/女中音'
                description = '声带中等，音色饱满，中低频扎实'
                comfortable_center = 262
                passaggio = ['G3-A3 (~196-220Hz)', 'D4-E4 (~294-330Hz)']
                comfortable_range_hz = (175, 440)
        
        # 使用预定义的声乐音域范围，而非简单乘法
        comfortable_range = comfortable_range_hz
        
        consistency = self._calculate_timbre_consistency(timbre_data)
        
        return {
            'gender': gender,
            'voice_type': voice_type,
            'description': description,
            'features': features,
            'comfortable_range_hz': comfortable_range,
            'comfortable_range_musical': self._hz_to_musical_range(comfortable_range),
            'passaggio_points': passaggio,
            'timbre_consistency': consistency,
            'confidence': confidence
        }
    
    def _estimate_formant_f1(self, timbre_data):
        """从MFCC估计第一共振峰F1（修复：更准确的性别区分）"""
        mfcc1 = timbre_data.get('mfcc_1_mean', 0)
        mfcc2 = timbre_data.get('mfcc_2_mean', 0)
        mfcc3 = timbre_data.get('mfcc_3_mean', 0)
        centroid = timbre_data.get('centroid', 0)
        rolloff = timbre_data.get('rolloff', 0)
        
        # 修复：基于频谱特征更准确地估计F1
        # 男声 F1: 400-700Hz (通常500-600Hz)
        # 女声 F1: 700-1000Hz (通常800-900Hz)
        
        # 基于MFCC1判断低频能量（男声通常有更强的低频）
        if mfcc1 > 80:
            # 强低频 → 男声特征
            base_f1 = 500 + mfcc2 * 2  # 500-650 范围
        elif mfcc1 > 40:
            # 中等低频 → 男中音或女低音
            base_f1 = 600 + mfcc2 * 3  # 550-750 范围
        else:
            # 弱低频 → 女声特征
            base_f1 = 750 + mfcc2 * 4  # 700-950 范围
        
        # 用频谱质心修正
        if centroid < 1500:
            # 暗音色 → 男声
            base_f1 = min(base_f1, 600)
        elif centroid < 2000:
            # 中等亮度
            base_f1 = max(450, min(base_f1, 750))
        elif centroid > 2500:
            # 亮音色 → 女声
            base_f1 = max(base_f1, 750)
        
        # 用rolloff（低频能量占比）进一步修正
        if rolloff < 1500:
            base_f1 = min(base_f1, 650)  # 低频多 → 男声
        elif rolloff > 2500:
            base_f1 = max(base_f1, 700)  # 高频多 → 女声
            
        return max(350, min(1100, base_f1))
    
    def _estimate_formant_f2(self, timbre_data):
        """估计第二共振峰F2"""
        mfcc3 = timbre_data.get('mfcc_3_mean', 0)
        mfcc4 = timbre_data.get('mfcc_4_mean', 0)
        
        f1 = self._estimate_formant_f1(timbre_data)
        f2_estimate = f1 + 1000 + (mfcc3 + mfcc4) * 5
        
        return max(1200, min(2500, f2_estimate))
    
    def _estimate_high_freq_ratio(self, timbre_data):
        """估计8kHz以上高频能量占比"""
        high_mfccs = [timbre_data.get(f'mfcc_{i}_mean', 0) for i in range(5, 13)]
        return sum(1 for m in high_mfccs if m > 0) / len(high_mfccs) if high_mfccs else 0
    
    def _calculate_timbre_consistency(self, timbre_data):
        """计算音色一致性"""
        mfcc_stds = [timbre_data.get(f'mfcc_{i}_std', 0) for i in range(13)]
        mean_std = np.mean(mfcc_stds) if mfcc_stds else 0
        return max(0, 100 - mean_std * 2)
    
    def _hz_to_musical_range(self, hz_range):
        """Hz范围转音名"""
        low, high = hz_range
        return {
            'low': self._hz_to_note(low),
            'high': self._hz_to_note(high),
            'center': self._hz_to_note((low + high) / 2)
        }
    
    def _hz_to_note(self, hz):
        """Hz转音名"""
        if hz <= 0:
            return "Unknown"
        midi = 69 + 12 * np.log2(hz / 440.0)
        midi = round(midi)
        notes = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
        octave = (midi // 12) - 1
        note = notes[midi % 12]
        return f"{note}{octave}"
    
    def _calibrate_with_speech(self, speech_path):
        """使用说话声校准生理声部"""
        try:
            y, sr = librosa.load(speech_path, sr=SAMPLE_RATE)
            
            f0, voiced_prob, _ = librosa.pyin(
                y, fmin=60, fmax=400, sr=sr, hop_length=160
            )
            
            valid_f0 = f0[(~np.isnan(f0)) & (f0 > 80) & (f0 < 350)]
            
            if len(valid_f0) < 50:
                print(f"    Speech calibration: too few valid frames ({len(valid_f0)})")
                return None
            
            kde = gaussian_kde(valid_f0)
            f_range = np.linspace(valid_f0.min(), valid_f0.max(), 1000)
            speaking_f0 = f_range[np.argmax(kde(f_range))]
            
            timbre = timbre_analyzer.extract(y, label=None, mean_pitch=speaking_f0)
            speech_physio = self._classify_physiological_voice(timbre, speaking_f0)
            
            return {
                'speaking_f0': float(speaking_f0),
                'speaking_note': self._hz_to_note(speaking_f0),
                'classification': speech_physio,
                'reliability': 'high' if len(valid_f0) > 200 else 'medium'
            }
        except Exception as e:
            print(f"    ERROR in speech calibration: {e}")
            traceback.print_exc()
            return None
    
    def _merge_calibration(self, singing_physio, speech_calibration):
        """融合唱歌分析和说话声校准"""
        if not speech_calibration:
            return singing_physio
        
        if singing_physio['voice_type'] == speech_calibration['classification']['voice_type']:
            singing_physio['confidence'] = 'very_high'
            singing_physio['calibration_note'] = '与说话声分析一致'
        else:
            singing_physio['voice_type'] = speech_calibration['classification']['voice_type']
            singing_physio['gender'] = speech_calibration['classification']['gender']
            singing_physio['comfortable_range_hz'] = speech_calibration['classification']['comfortable_range_hz']
            singing_physio['comfortable_range_musical'] = speech_calibration['classification']['comfortable_range_musical']
            singing_physio['passaggio_points'] = speech_calibration['classification']['passaggio_points']
            singing_physio['confidence'] = 'calibrated_by_speech'
            singing_physio['calibration_note'] = f'基于说话声{speech_calibration["speaking_note"]}校准'
        
        singing_physio['speech_calibration'] = speech_calibration
        return singing_physio
    
    def _analyze_singing_technique(self, y, sr, pitch_data, timbre_data, physiological):
        """
        演唱技术分析（增强：传入y用于音色变化分析）
        """
        tech = {}
        
        try:
            tech['vibrato'] = self._analyze_vibrato(pitch_data, sr)
        except Exception as e:
            print(f"    ERROR in vibrato analysis: {e}")
            tech['vibrato'] = {'detected': False, 'error': str(e)}
        
        try:
            tech['resonance'] = self._analyze_resonance(y, pitch_data, timbre_data, sr)
        except Exception as e:
            print(f"    ERROR in resonance analysis: {e}")
            tech['resonance'] = None
        
        try:
            tech['breath_control'] = self._analyze_breath_control(y, pitch_data, sr)
        except Exception as e:
            print(f"    ERROR in breath analysis: {e}")
            tech['breath_control'] = None
        
        # 关键：基于音色变化的换声点检测
        try:
            tech['register_transition'] = self._analyze_register_transition_timbre(
                y, sr, pitch_data, timbre_data, physiological
            )
        except Exception as e:
            print(f"    ERROR in transition analysis: {e}")
            traceback.print_exc()
            tech['register_transition'] = None
        
        try:
            tech['pitch_details'] = self._analyze_pitch_details(pitch_data)
        except Exception as e:
            print(f"    ERROR in pitch details: {e}")
            tech['pitch_details'] = None
        
        try:
            tech['overall_score'] = self._calculate_overall_technique_score(tech)
        except Exception as e:
            print(f"    ERROR calculating overall score: {e}")
            tech['overall_score'] = {'total_score': 0, 'level': '未知', 'breakdown': {}}
        
        return tech
    
    def _analyze_vibrato(self, pitch_data, sr):
        """颤音分析"""
        if not pitch_data or 'freq' not in pitch_data:
            return {'detected': False, 'reason': 'No pitch data'}
        
        f0 = np.array(pitch_data['freq'])
        
        valid_mask = (f0 > 80) & (f0 < 1000)
        f0_valid = f0[valid_mask]
        
        if len(f0_valid) < 100:
            return {'detected': False, 'reason': 'Too few valid pitch frames'}
        
        # 检测长音段
        note_segments = []
        current_note = []
        
        for f in f0_valid:
            if len(current_note) == 0 or abs(f - np.mean(current_note)) < 5:
                current_note.append(f)
            else:
                if len(current_note) > 20:
                    note_segments.append(np.array(current_note))
                current_note = [f]
        
        if current_note and len(current_note) > 20:
            note_segments.append(np.array(current_note))
        
        vibrato_stats = []
        
        for seg in note_segments:
            if len(seg) < 30:
                continue
            
            detrended = seg - np.mean(seg)
            extent = np.std(detrended)
            
            zero_crossings = np.sum(np.diff(np.sign(detrended)) != 0)
            duration = len(seg) * 0.01
            estimated_rate = zero_crossings / duration / 2 if duration > 0 else 0
            
            if 4 <= estimated_rate <= 9 and extent > 1:
                vibrato_stats.append({
                    'rate_hz': float(estimated_rate),
                    'extent_semitones': float(1200 * np.log2((np.mean(seg) + extent) / np.mean(seg)) / 100) if np.mean(seg) > 0 else 0,
                    'consistency': float(100 - np.std(detrended) / extent * 50) if extent > 0 else 0
                })
        
        if not vibrato_stats:
            return {
                'detected': False,
                'reason': '未检测到稳定颤音',
                'note': '可能是直声演唱或颤音不稳定'
            }
        
        avg_rate = np.mean([v['rate_hz'] for v in vibrato_stats])
        avg_extent = np.mean([v['extent_semitones'] for v in vibrato_stats])
        avg_consistency = np.mean([v['consistency'] for v in vibrato_stats])
        
        if avg_rate < 5.5:
            rate_eval = "偏慢，可能紧张或控制过度"
        elif avg_rate > 7.5:
            rate_eval = "偏快，可能气息不稳"
        else:
            rate_eval = "自然"
        
        if avg_extent < 0.3:
            extent_eval = "轻微，偏古典/克制"
        elif avg_extent > 1.0:
            extent_eval = "明显，偏流行/抒情"
        else:
            extent_eval = "适中"
        
        return {
            'detected': True,
            'rate_hz': float(avg_rate),
            'extent_semitones': float(avg_extent),
            'consistency': float(avg_consistency),
            'evaluation': f"{rate_eval}，{extent_eval}",
            'quality_score': float(max(0, 100 - abs(avg_rate - 6.5) * 10 - abs(avg_extent - 0.6) * 20)),
            'note_count': len(vibrato_stats)
        }
    
    def _analyze_resonance(self, y, pitch_data, timbre_data, sr):
        """共鸣/混声分析"""
        centroid = timbre_data.get('centroid', 0) if timbre_data else 0
        
        spec = np.abs(librosa.stft(y, n_fft=2048))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
        
        chest_band = (freqs >= 200) & (freqs <= 600)
        middle_band = (freqs >= 800) & (freqs <= 2000)
        head_band = (freqs >= 2500) & (freqs <= 5000)
        
        chest_energy = np.mean(spec[chest_band]) if np.any(chest_band) else 0
        middle_energy = np.mean(spec[middle_band]) if np.any(middle_band) else 0
        head_energy = np.mean(spec[head_band]) if np.any(head_band) else 0
        
        total = chest_energy + middle_energy + head_energy + 1e-10
        
        ratios = {
            'chest_ratio': float(chest_energy / total),
            'middle_ratio': float(middle_energy / total),
            'head_ratio': float(head_energy / total)
        }
        
        max_ratio = max(ratios, key=ratios.get)
        resonance_types = {
            'chest_ratio': '胸腔共鸣主导（低沉、有力）',
            'middle_ratio': '口咽共鸣主导（明亮、清晰）',
            'head_ratio': '头腔共鸣主导（轻盈、穿透）'
        }
        
        balance_score = 100 - abs(ratios['chest_ratio'] - 0.33) * 100 - \
                       abs(ratios['middle_ratio'] - 0.33) * 100 - \
                       abs(ratios['head_ratio'] - 0.33) * 100
        
        if ratios['head_ratio'] > 0.5 and centroid > 3000:
            nasality = "可能偏鼻音/过于明亮"
        elif ratios['chest_ratio'] > 0.6:
            nasality = "偏闷，可能位置靠后"
        else:
            nasality = "位置适中"
        
        return {
            'resonance_ratios': ratios,
            'dominant_resonance': resonance_types[max_ratio],
            'balance_score': float(balance_score),
            'nasality_assessment': nasality,
            'centroid': float(centroid),
            'mix_quality': '优秀' if balance_score > 70 else '良好' if balance_score > 50 else '需调整'
        }
    
    def _analyze_breath_control(self, y, pitch_data, sr):
        """气息控制分析"""
        spec = np.abs(librosa.stft(y, n_fft=2048))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
        
        harmonic_energy = 0
        noise_energy = 0
        
        if pitch_data and 'mean_freq' in pitch_data and pitch_data['mean_freq'] > 0:
            f0_mean = pitch_data['mean_freq']
            for i in range(1, 6):
                harmonic_mask = np.abs(freqs - f0_mean * i) < 50
                harmonic_energy += np.mean(spec[harmonic_mask]) if np.any(harmonic_mask) else 0
            
            noise_mask = np.ones_like(freqs, dtype=bool)
            for i in range(1, 6):
                harmonic_mask = np.abs(freqs - f0_mean * i) < 100
                noise_mask &= ~harmonic_mask
            noise_energy = np.mean(spec[noise_mask]) if np.any(noise_mask) else 0
        
        harmonic_to_noise = harmonic_energy / (noise_energy + 1e-10)
        
        rms = librosa.feature.rms(y=y)[0]
        dynamic_range = np.max(rms) / (np.mean(rms) + 1e-10) if np.mean(rms) > 0 else 1
        
        pitch_stability = pitch_data.get('stability', 0) if pitch_data else 0
        
        breath_support_score = min(100, harmonic_to_noise * 20 + dynamic_range * 10)
        
        if harmonic_to_noise > 5:
            breathiness = "气息扎实，声带闭合良好"
        elif harmonic_to_noise > 2:
            breathiness = "轻微气声，可能是风格或轻微漏气"
        else:
            breathiness = "气声明显，可能需要加强声带闭合训练"
        
        return {
            'harmonic_to_noise_ratio': float(harmonic_to_noise),
            'dynamic_range_db': float(20 * np.log10(dynamic_range)) if dynamic_range > 0 else 0,
            'pitch_stability': float(pitch_stability),
            'breath_support_score': float(breath_support_score),
            'breathiness_assessment': breathiness,
            'recommendation': '加强腹式呼吸训练' if breath_support_score < 60 else '气息控制良好'
        }
    
    def _analyze_register_transition_timbre(self, y, sr, pitch_data, timbre_data, physiological,
                                              enable_visualization: bool = True):
        """
        基于音色变化的换声点检测（Phase 1/2/3 完整版）
        
        改进点：
        1. 音高分bin聚合 - 平滑颤音/滑音波动
        2. 多特征融合 - 14维声学特征
        3. 声乐约束过滤 - 基于理论换声区范围
        4. 自适应参数 - 根据歌曲特征动态调整
        5. 基频同步分析 - Phase 3 波形形态分析
        6. 可视化输出 - 音高-特征热力图等
        """
        if not pitch_data or not timbre_data:
            return None
        
        try:
            # 自适应参数优化
            optimizer = AdaptiveParameterOptimizer()
            adaptive_params = optimizer.get_adaptive_thresholds(pitch_data, physiological)
            print(f"    自适应参数: MFCC阈值={adaptive_params['mfcc1_drop_threshold']:.1f}, "
                  f"基础置信度={adaptive_params['confidence_base']:.2f}")
            
            # 检测（使用Phase 3）
            if enable_visualization:
                # 生成可视化报告
                output_dir = OUTPUT_DIR / 'passaggio_analysis'
                result = detect_and_visualize(
                    y, sr, pitch_data, physiological,
                    output_dir=str(output_dir),
                    use_phase3=True
                )
                
                # 记录可视化文件
                viz_files = result.get('visualization_files', {})
                if viz_files:
                    print(f"    可视化报告已生成:")
                    for viz_type, viz_path in viz_files.items():
                        print(f"      - {viz_type}: {viz_path}")
            else:
                result = detect_passaggio(y, sr, pitch_data, physiological, use_phase3=True)
            
            # 添加自适应参数信息
            result['adaptive_params'] = adaptive_params
            
            # 转换结果为向后兼容的格式
            return self._convert_passaggio_result(result, physiological)
            
        except Exception as e:
            print(f"    ERROR in new passaggio detection: {e}")
            import traceback
            traceback.print_exc()
            # 降级到旧方法（保留原方法作为fallback）
            return self._analyze_register_transition_legacy(y, sr, pitch_data, physiological)
    
    def _convert_passaggio_result(self, result: dict, physiological: dict) -> dict:
        """将新检测器结果转换为报告格式"""
        
        if not result.get('detected'):
            return {
                'method': '音高分bin多特征融合（未检测到）',
                'detected_transitions': 0,
                'note': result.get('reason', '未检测到明显换声点'),
                'bins_analyzed': result.get('bins_analyzed', 0),
                'voice_type_reference': physiological.get('voice_type', 'Unknown') if physiological else 'Unknown',
                'theoretical_passaggio': physiological.get('passaggio_points', ['Unknown', 'Unknown']) if physiological else ['Unknown', 'Unknown']
            }
        
        # 构建转换后的结果
        first = result.get('first_passaggio')
        second = result.get('second_passaggio')
        
        # 构建"transitions"列表用于兼容旧格式
        transitions = []
        for cand in result.get('all_candidates', []):
            transitions.append({
                'time': 0,  # 新检测器不记录时间
                'pitch_hz': cand['pitch_hz'],
                'pitch_note': cand['pitch_note'],
                'centroid_jump': 0,  # 不再使用单一质心突变
                'direction': 'mixed',
                'confidence': cand['confidence'],
                'features_changed': cand.get('features_changed', [])
            })
        
        # 确定位置和描述
        if first and second:
            location = f"第一换声点 {first['pitch_note']} + 第二换声点 {second['pitch_note']}"
            location_desc = "检测到两个换声点"
            avg_pitch = (first['pitch_hz'] + second['pitch_hz']) / 2
        elif first:
            location = f"第一换声区 ({first['pitch_note']})"
            location_desc = "胸声向混声过渡"
            avg_pitch = first['pitch_hz']
        elif second:
            location = f"第二换声区 ({second['pitch_note']})"
            location_desc = "混声向头声过渡"
            avg_pitch = second['pitch_hz']
        else:
            location = "未确定"
            location_desc = "换声特征不明显"
            avg_pitch = 0
        
        # 统计分布
        candidates = result.get('all_candidates', [])
        zone_counts = {'第一换声区': 0, '第二换声区': 0, '其他': 0}
        
        for c in candidates:
            ptype = c.get('passaggio_type', 'unknown')
            if ptype == 'first':
                zone_counts['第一换声区'] += 1
            elif ptype == 'second':
                zone_counts['第二换声区'] += 1
            else:
                zone_counts['其他'] += 1
        
        return {
            'method': result.get('method', '音高分bin多特征融合检测'),
            'detected_transitions': result.get('candidates_total', 0),
            'average_pitch': float(avg_pitch) if avg_pitch > 0 else None,
            'location': location,
            'location_description': location_desc,
            'zone_distribution': zone_counts,
            'transitions': transitions[:5],
            'first_passaggio': first,
            'second_passaggio': second,
            'bins_analyzed': result.get('bins_analyzed', 0),
            'confidence_summary': result.get('confidence_summary', {}),
            'assessment': result.get('assessment', ''),
            'voice_type_reference': physiological.get('voice_type', 'Unknown') if physiological else 'Unknown',
            'theoretical_passaggio': physiological.get('passaggio_points', ['Unknown', 'Unknown']) if physiological else ['Unknown', 'Unknown'],
            'improvement_note': '使用音高分bin聚合，误检率显著降低'
        }
    
    def _analyze_register_transition_legacy(self, y, sr, pitch_data, physiological):
        """
        旧的换声点检测方法（作为fallback保留）
        基于频谱质心突变的逐帧检测
        """
        print("    [Fallback] Using legacy passaggio detection...")
        
        f0 = np.array(pitch_data['freq'])
        times = np.array(pitch_data['times'])
        
        valid_mask = (f0 > 80) & (f0 < 1000)
        f0_valid = f0[valid_mask]
        times_valid = times[valid_mask]
        
        if len(f0_valid) < 50:
            return None
        
        hop_length = 512
        centroids = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length)[0]
        centroid_times = librosa.frames_to_time(range(len(centroids)), sr=sr, hop_length=hop_length)
        
        centroid_diff = np.diff(centroids)
        threshold = np.std(centroid_diff) * 2 if len(centroid_diff) > 0 else 500
        threshold = max(threshold, 300)
        
        sudden_changes = np.where(np.abs(centroid_diff) > threshold)[0]
        
        transitions = []
        for idx in sudden_changes:
            t = centroid_times[idx]
            time_diff = np.abs(times_valid - t)
            if len(time_diff) == 0:
                continue
            pitch_idx = np.argmin(time_diff)
            pitch_at_transition = f0_valid[pitch_idx] if pitch_idx < len(f0_valid) else 0
            
            gender = physiological.get('gender', 'male') if physiological else 'male'
            if gender == 'male':
                in_valid_range = 130 < pitch_at_transition < 450
            else:
                in_valid_range = 200 < pitch_at_transition < 700
            
            if in_valid_range:
                transitions.append({
                    'time': float(t),
                    'pitch_hz': float(pitch_at_transition),
                    'pitch_note': self._hz_to_note(pitch_at_transition),
                    'centroid_jump': float(centroid_diff[idx]),
                    'direction': 'brighter' if centroid_diff[idx] > 0 else 'darker'
                })
        
        voice_type = physiological.get('voice_type', 'Baritone/男中音') if physiological else 'Baritone/男中音'
        
        if transitions:
            pitches = [t['pitch_hz'] for t in transitions]
            avg_pitch = np.mean(pitches)
            
            if 160 <= avg_pitch < 210:
                location = "第一换声区 (E3-G#3)"
                location_desc = "胸声向混声过渡"
            elif 210 <= avg_pitch < 260:
                location = "混声区 (A3-C4)"
                location_desc = "混声区"
            elif 260 <= avg_pitch < 350:
                location = "第二换声区 (C#4-F4)"
                location_desc = "混声向头声过渡"
            else:
                location = f"其他区域 ({avg_pitch:.0f}Hz)"
                location_desc = "可能不是典型换声"
            
            zone_counts = {
                '第一换声区(160-210Hz)': len([p for p in pitches if 160 <= p < 210]),
                '第二换声区(260-350Hz)': len([p for p in pitches if 260 <= p < 350]),
                '其他': len([p for p in pitches if p < 160 or (210 <= p < 260) or p >= 350])
            }
            
            return {
                'method': '基于频谱质心突变（legacy fallback）',
                'detected_transitions': len(transitions),
                'average_pitch': float(avg_pitch),
                'location': location,
                'location_description': location_desc,
                'zone_distribution': zone_counts,
                'transitions': transitions[:5],
                'threshold_used': float(threshold),
                'assessment': f"检测到{len(transitions)}次音色突变（旧方法，可能包含颤音误检）",
                'voice_type_reference': voice_type,
                'theoretical_passaggio': physiological.get('passaggio_points', ['Unknown', 'Unknown']) if physiological else ['Unknown', 'Unknown'],
                'warning': '使用的是旧版检测方法，误检率较高'
            }
        
        return {
            'method': '基于频谱质心突变（legacy fallback）',
            'detected_transitions': 0,
            'note': '未检测到明显音色突变',
            'voice_type_reference': voice_type,
            'theoretical_passaggio': physiological.get('passaggio_points', ['Unknown', 'Unknown']) if physiological else ['Unknown', 'Unknown']
        }
    
    def _analyze_pitch_details(self, pitch_data):
        """音准细节分析"""
        if not pitch_data or 'freq' not in pitch_data:
            return None
        
        f0 = np.array(pitch_data['freq'])
        
        valid_mask = (f0 > 65) & (f0 < 600)  # 修复：同步调整范围
        f0_valid = f0[valid_mask]
        
        if len(f0_valid) < 20:
            return None
        
        f0_diff = np.diff(f0_valid)
        slides = []
        current_slide = []
        
        for i, diff in enumerate(f0_diff):
            if 0.5 < abs(diff) < 15:
                current_slide.append((i, diff))
            else:
                if len(current_slide) > 3:
                    slides.append({
                        'duration_frames': len(current_slide),
                        'total_change': sum(d for _, d in current_slide),
                        'direction': 'up' if current_slide[0][1] > 0 else 'down'
                    })
                current_slide = []
        
        return {
            'slide_count': len(slides),
            'slide_types': {
                'up': sum(1 for s in slides if s['direction'] == 'up'),
                'down': sum(1 for s in slides if s['direction'] == 'down')
            },
            'ornament_count': 0,
            'style_assessment': '装饰音丰富' if len(slides) > 5 else '简洁直接' if len(slides) < 2 else '适度装饰'
        }
    
    def _calculate_overall_technique_score(self, tech_data):
        """综合技术评分"""
        scores = []
        
        vibrato = tech_data.get('vibrato', {})
        if vibrato.get('detected'):
            scores.append(vibrato.get('quality_score', 60) * 0.25)
        else:
            scores.append(60 * 0.25)
        
        resonance = tech_data.get('resonance', {})
        scores.append(resonance.get('balance_score', 60) * 0.25 if resonance else 60 * 0.25)
        
        breath = tech_data.get('breath_control', {})
        scores.append(min(100, breath.get('breath_support_score', 60)) * 0.25 if breath else 60 * 0.25)
        
        transition = tech_data.get('register_transition', {})
        if transition and transition.get('detected_transitions', 0) > 0:
            # 有音色突变：基于数量和位置评分
            count = transition.get('detected_transitions', 0)
            score = min(90, 60 + count * 5)  # 每次突变+5分，最高90
            scores.append(score * 0.25)
        else:
            scores.append(70 * 0.25)  # 无突变给基础分
        
        total = sum(scores)
        
        return {
            'total_score': float(total),
            'level': '专业级' if total > 85 else '高级' if total > 75 else '中级' if total > 65 else '初级',
            'breakdown': {
                'vibrato': scores[0] / 0.25 if scores else 0,
                'resonance': scores[1] / 0.25 if len(scores) > 1 else 0,
                'breath': scores[2] / 0.25 if len(scores) > 2 else 0,
                'transition': scores[3] / 0.25 if len(scores) > 3 else 0
            }
        }
    
    def _generate_passaggio_advice(self, transition, physiological, pitch_data):
        """
        基于检测到的换声点和理论换声点，生成实用建议（增强版）
        支持新的first_passaggio/second_passaggio格式
        """
        if not transition or not physiological:
            return None
        
        advice = {
            '实际vs理论': '',
            '演唱建议': '',
            '技术评估': '',
            '调性建议': ''
        }
        
        # 获取理论换声点（解析频率值）
        theoretical = physiological.get('passaggio_points', ['Unknown', 'Unknown'])
        voice_type = physiological.get('voice_type', '')
        
        # 解析理论换声点频率
        def extract_freq(passaggio_str):
            """从类似 'D3-E3 (~147-165Hz)' 的字符串中提取频率"""
            import re
            match = re.search(r'~(\d+)-(\d+)Hz', passaggio_str)
            if match:
                return (int(match.group(1)) + int(match.group(2))) / 2
            return None
        
        first_theoretical_freq = extract_freq(theoretical[0]) if len(theoretical) > 0 and theoretical[0] != 'Unknown' else None
        second_theoretical_freq = extract_freq(theoretical[1]) if len(theoretical) > 1 and theoretical[1] != 'Unknown' else None
        
        # 获取实际检测到的换声点（优先使用新的格式）
        first_detected = transition.get('first_passaggio')
        second_detected = transition.get('second_passaggio')
        detected_transitions = transition.get('transitions', [])
        
        # 提取检测到的频率
        first_detected_freq = first_detected['pitch_hz'] if first_detected else None
        second_detected_freq = second_detected['pitch_hz'] if second_detected else None
        avg_detected_pitch = transition.get('average_pitch', 0)
        
        # 分析歌曲音高分布与换声点的关系
        song_pitches = [f for f in pitch_data.get('freq', []) if 80 < f < 1000] if pitch_data else []
        
        # 比较实际vs理论换声点
        comparisons = []
        
        if first_detected_freq and first_theoretical_freq:
            diff = abs(first_detected_freq - first_theoretical_freq)
            if diff < 20:
                comparisons.append(f"第一换声点({first_detected['pitch_note']})与理论值接近，偏差{diff:.0f}Hz")
            elif first_detected_freq < first_theoretical_freq - 30:
                comparisons.append(f"第一换声点偏低({first_detected_freq:.0f}Hz vs {first_theoretical_freq:.0f}Hz)，可能换声过早")
            else:
                comparisons.append(f"第一换声点位置{first_detected['pitch_note']}({first_detected_freq:.0f}Hz)")
        
        if second_detected_freq and second_theoretical_freq:
            diff = abs(second_detected_freq - second_theoretical_freq)
            if diff < 25:
                comparisons.append(f"第二换声点({second_detected['pitch_note']})与理论值接近")
            else:
                comparisons.append(f"第二换声点位置{second_detected['pitch_note']}({second_detected_freq:.0f}Hz)")
        
        if comparisons:
            advice['实际vs理论'] = "；".join(comparisons)
        elif not detected_transitions:
            advice['实际vs理论'] = "未检测到明显的音色突变，换声可能较平滑"
            advice['技术评估'] = "换声技术较为成熟，无明显断裂感"
        else:
            advice['实际vs理论'] = f"检测到{len(detected_transitions)}个候选点，但位置不够典型"
        
        # 技术评估
        confidence_summary = transition.get('confidence_summary', {})
        high_conf = confidence_summary.get('high', 0)
        
        if first_detected and first_detected.get('confidence', 0) > 0.8:
            advice['技术评估'] = "第一换声点特征明显，音色变化清晰"
        elif high_conf >= 1:
            advice['技术评估'] = "换声特征较明显，建议针对换声区进行专项练习"
        elif detected_transitions:
            advice['技术评估'] = "换声有一定波动，可通过混声练习提升平滑度"
        
        # 分析歌曲key与换声点的关系
        if song_pitches:
            song_mean = np.mean(song_pitches)
            song_max = np.max(song_pitches)
            song_min = np.min(song_pitches)
            
            # 确定参考换声点频率
            reference_freq = first_detected_freq or first_theoretical_freq
            
            if reference_freq:
                # 检查歌曲是否频繁经过换声点
                near_passaggio_count = sum(1 for p in song_pitches 
                                          if abs(p - reference_freq) < 30)
                near_passaggio_ratio = near_passaggio_count / len(song_pitches) * 100
                
                if near_passaggio_ratio > 15:
                    advice['演唱建议'] = f"歌曲有{near_passaggio_ratio:.0f}%的时间在第一换声点附近，需要注意换声技术的稳定性"
                else:
                    advice['演唱建议'] = "歌曲与换声点重叠较少，相对容易演唱"
                
                # 建议调整key
                if song_max > reference_freq and song_mean > reference_freq * 0.9:
                    if '男低音' in voice_type or 'Bass' in voice_type:
                        advice['调性建议'] = "歌曲音域偏高，建议降2-3个半音，让高音落在舒适区"
                    elif '男中音' in voice_type or 'Baritone' in voice_type:
                        advice['调性建议'] = "高音区在换声点以上，可根据舒适度降1-2个半音"
                    elif '男高音' in voice_type or 'Tenor' in voice_type:
                        advice['调性建议'] = "音域适合男高音，如感吃力可降1个半音"
                    elif '女' in voice_type:
                        advice['调性建议'] = "当前key对女声声部较为合适"
                elif song_mean < reference_freq * 0.7:
                    advice['调性建议'] = "歌曲整体偏低，可能需要加强胸腔共鸣来保持音色统一"
                else:
                    advice['调性建议'] = "歌曲音域与舒适区匹配度较好"
        
        return advice
    
    def _generate_enhanced_report(self, input_path, voc_path, acc_path, shifted_path,
                                  pitch_data, timbre_data, physiological, tech_data, sr):
        """生成增强版报告"""
        # 确保数据不为None
        pitch_data = pitch_data or {'times': [], 'freq': [], 'conf': [], 'mean_freq': 0, 'stability': 0, 'min_freq': 0, 'max_freq': 0}
        timbre_data = timbre_data or {}
        physiological = physiological or {
            'gender': 'unknown',
            'voice_type': 'Unknown/未知',
            'description': '分析失败',
            'comfortable_range_hz': (100, 400),
            'comfortable_range_musical': {'low': 'Unknown', 'high': 'Unknown', 'center': 'Unknown'},
            'passaggio_points': ['Unknown', 'Unknown'],
            'timbre_consistency': 0,
            'confidence': 'low'
        }
        tech_data = tech_data or {
            'overall_score': {'total_score': 0, 'level': '未知', 'breakdown': {}},
            'vibrato': {'detected': False},
            'resonance': None,
            'breath_control': None,
            'register_transition': None,
            'pitch_details': None
        }
        
        # 演唱表现维度
        mean_freq = pitch_data.get('mean_freq', 0)
        stability = pitch_data.get('stability', 0)
        
        performance = {
            "本次演唱音高": {
                "平均频率": f"{mean_freq:.1f} Hz" if mean_freq > 0 else "N/A",
                "音高范围": self._get_pitch_range(pitch_data.get('freq', [])),
                "音准稳定性": f"{stability:.1f}%" if stability > 0 else "N/A",
                "演唱评价": self._get_singing_eval(stability) if stability > 0 else "N/A"
            }
        }
        
        # 生理特征维度
        physio_report = {
            "生理性别": "男声" if physiological.get('gender') == 'male' else "女声" if physiological.get('gender') == 'female' else "不确定",
            "判定声部": physiological.get('voice_type', 'Unknown'),
            "声部特征": physiological.get('description', '无描述'),
            "换声点位置": physiological.get('passaggio_points', ['Unknown', 'Unknown']),
            "自然舒适音域": {
                "频率范围": f"{physiological['comfortable_range_hz'][0]:.0f} - {physiological['comfortable_range_hz'][1]:.0f} Hz",
                "音名范围": f"{physiological['comfortable_range_musical']['low']} - {physiological['comfortable_range_musical']['high']}",
                "最佳音区": physiological['comfortable_range_musical']['center']
            },
            "音色一致性": f"{physiological.get('timbre_consistency', 0):.1f}%",
            "判定置信度": physiological.get('confidence', 'low')
        }
        
        if 'calibration_note' in physiological:
            physio_report['校准说明'] = physiological['calibration_note']
        
        # 匹配分析
        match_analysis = {}
        current_pitch = pitch_data.get('mean_freq', 0)
        voice_type = physiological.get('voice_type', '')
        if current_pitch > 0:
            low, high = physiological['comfortable_range_hz']
            
            # 获取换声点信息
            passaggio = physiological.get('passaggio_points', ['Unknown', 'Unknown'])
            
            if low <= current_pitch <= high:
                # 在舒适区内，进一步检查是否在最佳音区
                center_note = physiological['comfortable_range_musical']['center']
                match_status = "✅ 最佳匹配"
                match_desc = "当前演唱在自然舒适区内，音色发挥最佳"
                
                # 根据声部类型给出个性化建议
                if '男低音' in voice_type or 'Bass' in voice_type:
                    recommendation = "当前key适合男低音，可充分发挥浑厚音色优势"
                elif '男中音' in voice_type or 'Baritone' in voice_type:
                    recommendation = "当前key适合男中音，胸腔与头腔共鸣可良好平衡"
                elif '男高音' in voice_type or 'Tenor' in voice_type:
                    recommendation = "当前key适合男高音，可展现明亮通透的高音区"
                elif '女高音' in voice_type or 'Soprano' in voice_type:
                    recommendation = "当前key适合女高音，高音区表现力强"
                elif '女中音' in voice_type or 'Alto' in voice_type:
                    recommendation = "当前key适合女中音，中音区音色饱满"
                else:
                    recommendation = "当前key非常适合，可充分发挥音色优势"
                    
            elif current_pitch > high:
                excess = (current_pitch / high - 1) * 100
                match_status = "⚠️ 高音挤压"
                match_desc = f"超出舒适区上部约{excess:.0f}%，可能需要硬挤或换声"
                semitones_down = int(12 * np.log2(current_pitch / high)) if high > 0 else 0
                
                # 根据声部类型给出降调建议
                if '男低音' in voice_type or 'Bass' in voice_type:
                    recommendation = f"建议降调{semitones_down}个半音，男低音不宜长期演唱过高音区"
                elif '男中音' in voice_type or 'Baritone' in voice_type:
                    recommendation = f"建议降调{semitones_down}个半音，避开第二换声点以上的挤压区"
                elif '男高音' in voice_type or 'Tenor' in voice_type:
                    recommendation = f"建议降调{semitones_down}个半音，即使是男高音也需注意舒适音域"
                else:
                    recommendation = f"建议降调{semitones_down}个半音回到舒适区"
                    
            else:
                deficit = (1 - current_pitch / low) * 100 if low > 0 else 0
                match_status = "⚠️ 低音不足"
                match_desc = f"低于舒适区下部约{deficit:.0f}%，可能气息支撑不足"
                semitones_up = int(12 * np.log2(low / current_pitch)) if current_pitch > 0 else 0
                
                if '男低音' in voice_type or 'Bass' in voice_type:
                    recommendation = f"建议升调{semitones_up}个半音，男低音在过低音区会失去音色优势"
                else:
                    recommendation = f"建议升调{semitones_up}个半音或加强胸腔共鸣"
            
            match_analysis = {
                "匹配状态": match_status,
                "详细说明": match_desc,
                "建议": recommendation,
                "生理最佳音区": physiological['comfortable_range_musical']['center'],
                "本次演唱音区": self._hz_to_note(current_pitch)
            }
            
            # 添加换声点提示
            if passaggio and passaggio[0] != 'Unknown':
                match_analysis["换声点提示"] = f"注意在 {passaggio[0]} 和 {passaggio[1]} 附近的换声处理"
        else:
            match_analysis = {"匹配状态": "无法分析（无音高数据）"}
        
        # 技术分析维度
        tech_report = {
            "综合技术评分": f"{tech_data['overall_score']['total_score']:.1f}分",
            "技术等级": tech_data['overall_score']['level'],
            "分项得分": {
                "颤音质量": f"{tech_data['overall_score']['breakdown'].get('vibrato', 0):.1f}分",
                "共鸣平衡": f"{tech_data['overall_score']['breakdown'].get('resonance', 0):.1f}分",
                "气息支撑": f"{tech_data['overall_score']['breakdown'].get('breath', 0):.1f}分",
                "换声技术": f"{tech_data['overall_score']['breakdown'].get('transition', 0):.1f}分"
            }
        }
        
        # 颤音详情
        vibrato = tech_data.get('vibrato', {})
        if vibrato.get('detected'):
            tech_report['颤音分析'] = {
                "颤音频率": f"{vibrato['rate_hz']:.1f} Hz",
                "颤音幅度": f"{vibrato['extent_semitones']:.2f} 半音",
                "稳定性": f"{vibrato['consistency']:.1f}%",
                "评价": vibrato['evaluation'],
                "质量分": f"{vibrato['quality_score']:.1f}分"
            }
        else:
            tech_report['颤音分析'] = vibrato
        
        # 共鸣详情
        resonance = tech_data.get('resonance')
        if resonance:
            tech_report['共鸣分析'] = {
                "共鸣比例": {
                    "胸腔": f"{resonance['resonance_ratios']['chest_ratio']*100:.1f}%",
                    "口咽": f"{resonance['resonance_ratios']['middle_ratio']*100:.1f}%",
                    "头腔": f"{resonance['resonance_ratios']['head_ratio']*100:.1f}%"
                },
                "主导共鸣": resonance['dominant_resonance'],
                "平衡度": f"{resonance['balance_score']:.1f}分",
                "位置评估": resonance['nasality_assessment'],
                "混声质量": resonance['mix_quality']
            }
        
        # 气息详情
        breath = tech_data.get('breath_control')
        if breath:
            tech_report['气息控制'] = {
                "谐噪比": f"{breath['harmonic_to_noise_ratio']:.2f}",
                "动态范围": f"{breath['dynamic_range_db']:.1f} dB",
                "气息支撑分": f"{breath['breath_support_score']:.1f}分",
                "评估": breath['breathiness_assessment'],
                "建议": breath['recommendation']
            }
        
        # 换声分析（增强：基于音色变化）
        transition = tech_data.get('register_transition')
        if transition:
            tech_report['换声分析'] = {
                "检测方法": transition.get('method', '未知'),
                "检测到的音色突变": transition.get('detected_transitions', 0),
                "主要位置": transition.get('location', '未确定'),
                "位置说明": transition.get('location_description', ''),
                "理论换声点": transition.get('theoretical_passaggio', ['Unknown', 'Unknown']),
                "评估": transition.get('assessment', '')
            }
            
            if transition.get('zone_distribution'):
                tech_report['换声分析']['区间分布'] = transition['zone_distribution']
            
            if transition.get('transitions'):
                tech_report['换声分析']['典型突变'] = transition['transitions'][:3]
            
            # 如果没有检测到突变，显示音高分布
            if transition.get('pitch_distribution'):
                tech_report['换声分析']['音高分布'] = transition['pitch_distribution']
                tech_report['换声分析']['声区占比'] = transition.get('common_ranges', {})
            
            # 添加换声点建议
            passaggio_advice = self._generate_passaggio_advice(
                transition, physiological, pitch_data
            )
            if passaggio_advice:
                tech_report['换声分析']['建议'] = passaggio_advice
        
        # 音准细节
        pitch_details = tech_data.get('pitch_details')
        if pitch_details:
            tech_report['音准细节'] = {
                "滑音使用": f"{pitch_details['slide_count']}次（上滑{pitch_details['slide_types']['up']}, 下滑{pitch_details['slide_types']['down']}）",
                "装饰音": f"{pitch_details['ornament_count']}次",
                "风格": pitch_details['style_assessment']
            }
        
        # 组装最终报告
        report = {
            "基本信息": {
                "输入文件": str(input_path),
                "人声输出": str(voc_path),
                "伴奏输出": str(acc_path),
                "升降调输出": str(shifted_path) if shifted_path else "无",
                "采样率": sr
            },
            "演唱表现": performance,
            "生理特征": physio_report,
            "匹配分析": match_analysis,
            "技术分析": tech_report
        }
        
        # 保留详细数据
        if pitch_data.get('times'):
            report["详细数据_时间轴"] = {
                "时间": [f"{t:.2f}s" for t in pitch_data['times']],
                "音高(Hz)": [f"{f:.1f}" for f in pitch_data['freq']],
                "置信度": [f"{c:.2f}" for c in pitch_data['conf']]
            }
        
        if timbre_data:
            report["详细数据_MFCC"] = {
                k: v for k, v in timbre_data.items() 
                if k.startswith('mfcc')
            }
        
        return report
    
    def _get_pitch_range(self, freq_list):
        """计算音高范围（过滤噪声）"""
        valid = [f for f in freq_list if 65 <= f <= 600]  # 修复：同步调整范围
        if len(valid) < 5:
            return "无法检测（有效音高太少）"
        return f"{min(valid):.0f} - {max(valid):.0f} Hz (共{len(valid)}个有效帧)"
    
    def _get_singing_eval(self, stability):
        """演唱评价"""
        if stability > 90: return "优秀 (非常稳定)"
        elif stability > 80: return "良好 (较稳定)"
        elif stability > 70: return "一般 (有波动)"
        else: return "需练习 (不稳定)"
    
    def _analyze_pitch(self, vocals, sr):
        """CPU音高检测（修复：彻底过滤无效音高）"""
        try:
            if torch.is_tensor(vocals):
                vocals = vocals.cpu().numpy()
            if vocals.ndim > 1:
                vocals = vocals.mean(axis=0)
            vocals = vocals.flatten()
            
            if len(vocals) == 0:
                print("    ERROR: Empty audio for pitch analysis")
                return None
            
            target_sr = 16000
            if sr != target_sr:
                vocals = librosa.resample(vocals, orig_sr=sr, target_sr=target_sr)
                sr = target_sr
            
            f0, voiced_prob, _ = librosa.pyin(
                vocals, 
                fmin=65,   # 修复：提高下限，过滤低频噪声
                fmax=600,  # 修复：降低上限，男声一般不超过500Hz，女声一般不超过600Hz
                sr=sr,
                hop_length=160
            )
            
            times = np.arange(len(f0)) * 160 / sr if f0 is not None else np.array([])
            
            if f0 is not None:
                # 严格过滤：只保留65-600Hz（修复：与pyin参数一致，排除高频谐波/噪声）
                valid_mask = (~np.isnan(f0)) & (f0 >= 65) & (f0 <= 600)
                valid_f0 = f0[valid_mask]
                
                print(f"    DEBUG: Total frames={len(f0)}, Valid frames={len(valid_f0)} ({len(valid_f0)/len(f0)*100:.1f}%)")
                
                if len(valid_f0) > 0:
                    # 只返回有效帧
                    valid_times = times[valid_mask]
                    valid_conf = voiced_prob[valid_mask] if voiced_prob is not None else np.ones_like(valid_f0)
                    
                    return {
                        'times': valid_times.tolist(),
                        'freq': valid_f0.tolist(),
                        'conf': valid_conf.tolist(),
                        'mean_freq': float(np.mean(valid_f0)),
                        'stability': float(100 - np.std(valid_f0)/10),
                        'min_freq': float(np.min(valid_f0)),
                        'max_freq': float(np.max(valid_f0)),
                        'valid_ratio': float(len(valid_f0) / len(f0))
                    }
            
            return {
                'times': [],
                'freq': [],
                'conf': [],
                'mean_freq': 0,
                'stability': 0,
                'min_freq': 0,
                'max_freq': 0,
                'valid_ratio': 0
            }
            
        except Exception as e:
            print(f"    ERROR in pitch analysis: {e}")
            traceback.print_exc()
            return {
                'times': [], 'freq': [], 'conf': [],
                'mean_freq': 0, 'stability': 0, 
                'min_freq': 0, 'max_freq': 0,
                'valid_ratio': 0
            }
    
    def _save(self, audio, sr, path):
        """保存音频（修复维度）"""
        try:
            if torch.is_tensor(audio):
                audio = audio.cpu().numpy()
            
            audio = np.asarray(audio, dtype=np.float32)
            
            if audio.ndim == 1:
                pass
            elif audio.ndim == 2:
                if audio.shape[0] == 1:
                    audio = audio[0]
                elif audio.shape[0] == 2:
                    audio = audio.T
                elif audio.shape[1] <= 2:
                    pass
                else:
                    audio = audio.mean(axis=0)
            elif audio.ndim > 2:
                while audio.ndim > 2:
                    audio = audio.squeeze()
                if audio.ndim == 2 and audio.shape[0] <= 2:
                    audio = audio.T
            
            if len(audio) == 0:
                print(f"    ERROR: Audio is empty after processing!")
                return False
            
            max_val = np.max(np.abs(audio))
            if max_val > 1:
                audio = audio / max_val * 0.95
            
            if max_val == 0:
                print(f"    ERROR: Audio is all zeros!")
                return False
            
            sf.write(path, audio, sr)
            return True
            
        except Exception as e:
            print(f"    ERROR in _save: {e}")
            traceback.print_exc()
            return False


processor = AudioProcessor()
