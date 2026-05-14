"""
Gradio 3.50.2 兼容版本 - 适配增强版报告结构（含音色变化换声点）
"""
import gradio as gr
from pathlib import Path
import json
import threading
import time
import sys
import asyncio
import warnings

# 修复 Windows asyncio 警告
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

warnings.filterwarnings('ignore', message='.*flash attention.*')
warnings.filterwarnings('ignore', category=UserWarning)

from config import INPUT_DIR, OUTPUT_DIR, DEVICE_NAME
from audio_processor import processor
from realtime_processor import realtime
from timbre_analyzer import timbre_analyzer

realtime_status = {"running": False, "last_note": "-"}


def safe_float(value, default=0):
    """安全转换为float"""
    try:
        if isinstance(value, str):
            value = value.replace('分', '').replace('%', '').replace('Hz', '').strip()
        return float(value) if value is not None else default
    except (ValueError, TypeError):
        return default


def process_file(audio_file, shift, analyze, singer, save_stems=False, speech_sample=None):
    """处理上传文件"""
    if not audio_file:
        return [None]*3 + ["No file"]*2 + [""]
    
    src = Path(audio_file)
    dst = INPUT_DIR / src.name
    dst.write_bytes(src.read_bytes())
    
    try:
        result = processor.process(
            src.name, 
            shift=int(shift), 
            analyze=analyze, 
            singer=singer or None,
            save_stems=save_stems,
            speech_sample=speech_sample
        )
        
        if "error" in result:
            return [None]*3 + [f"Error: {result['error']}"]*2 + [result['error']]
        
        basic = result.get("基本信息", {})
        performance = result.get("演唱表现", {})
        physiological = result.get("生理特征", {})
        match = result.get("匹配分析", {})
        tech = result.get("技术分析", {})
        
        voc_path = basic.get("人声输出")
        acc_path = basic.get("伴奏输出")
        shifted_path = basic.get("升降调输出") if basic.get("升降调输出") != "无" else None
        
        # 演唱表现
        pitch_data = performance.get("本次演唱音高", {})
        pitch_txt = f"""【演唱表现】
• 平均频率: {pitch_data.get('平均频率', 'N/A')}
• 音高范围: {pitch_data.get('音高范围', 'N/A')}
• 音准稳定性: {pitch_data.get('音准稳定性', 'N/A')}
• 演唱评价: {pitch_data.get('演唱评价', 'N/A')}""" if pitch_data.get('平均频率') != 'N/A' else "未分析"
        
        # 生理特征
        physio_txt = f"""【生理特征】
• 判定声部: {physiological.get('判定声部', 'N/A')}
• 生理性别: {physiological.get('生理性别', 'N/A')}
• 声部特征: {physiological.get('声部特征', 'N/A')}
• 换声点: {', '.join(physiological.get('换声点位置', ['N/A']))}
• 自然舒适音域: {physiological.get('自然舒适音域', {}).get('音名范围', 'N/A')}
• 音色一致性: {physiological.get('音色一致性', 'N/A')}
• 判定置信度: {physiological.get('判定置信度', 'N/A')}""" if physiological.get('判定声部') else "未分析"

        # 匹配分析
        match_txt = f"""【匹配分析】
• 匹配状态: {match.get('匹配状态', 'N/A')}
• 详细说明: {match.get('详细说明', 'N/A')}
• 建议: {match.get('建议', 'N/A')}
• 生理最佳音区: {match.get('生理最佳音区', 'N/A')}
• 本次演唱音区: {match.get('本次演唱音区', 'N/A')}""" if match.get('匹配状态') else "未分析"

        # 技术分析（增强：音色变化换声点）
        tech_txt = "【技术分析】\n"
        if tech:
            # 综合评分
            total_score = safe_float(tech.get('综合技术评分', '0'), 0)
            tech_txt += f"• 综合评分: {total_score:.1f}分 ({tech.get('技术等级', 'N/A')})\n"
            
            # 颤音
            vibrato = tech.get('颤音分析', {})
            if vibrato and vibrato.get('detected'):
                rate = safe_float(vibrato.get('颤音频率'), 0)
                tech_txt += f"• 颤音: {rate:.1f}Hz, {vibrato.get('评价', '')}\n"
            else:
                reason = vibrato.get('reason', '未检测到') if isinstance(vibrato, dict) else '未分析'
                tech_txt += f"• 颤音: {reason}\n"
            
            # 共鸣
            resonance = tech.get('共鸣分析', {})
            if resonance:
                balance = safe_float(resonance.get('平衡度'), 0)
                tech_txt += f"• 共鸣: {resonance.get('主导共鸣', 'N/A')}, 平衡度{balance:.0f}分\n"
            
            # 气息
            breath = tech.get('气息控制', {})
            if breath:
                support = safe_float(breath.get('气息支撑分'), 0)
                tech_txt += f"• 气息: {breath.get('评估', 'N/A')}, 支撑分{support:.0f}\n"
            
            # 换声分析（增强：基于音色变化）
            transition = tech.get('换声分析', {})
            if transition:
                method = transition.get('检测方法', '未知')
                mutations = transition.get('检测到的音色突变', 0)
                location = transition.get('主要位置', '未确定')
                assessment = transition.get('评估', '')
                
                tech_txt += f"\n【换声点分析（基于音色变化）】\n"
                tech_txt += f"• 检测方法: {method}\n"
                tech_txt += f"• 音色突变次数: {mutations}\n"
                tech_txt += f"• 主要位置: {location}\n"
                tech_txt += f"• 理论换声点: {', '.join(transition.get('理论换声点', ['Unknown']))}\n"
                tech_txt += f"• 评估: {assessment}\n"
                
                # 区间分布
                zones = transition.get('区间分布', {})
                if zones:
                    tech_txt += f"• 区间分布:\n"
                    for zone, count in zones.items():
                        tech_txt += f"  - {zone}: {count}次\n"
                
                # 如果没有突变，显示音高分布
                if mutations == 0 and transition.get('音高分布'):
                    tech_txt += f"\n• 音高分布（未检测到明显音色突变）:\n"
                    for percentile, data in transition.get('音高分布', {}).items():
                        tech_txt += f"  - {percentile}: {data.get('note', 'N/A')} ({data.get('hz', 0):.0f}Hz)\n"
                    
                    ranges = transition.get('声区占比', {})
                    if ranges:
                        tech_txt += f"\n• 声区占比:\n"
                        for range_name, percentage in ranges.items():
                            tech_txt += f"  - {range_name}: {percentage}\n"
            else:
                tech_txt += "• 换声分析: 未分析\n"
        else:
            tech_txt += "未分析"
        
        full_analysis = f"{pitch_txt}\n\n{physio_txt}\n\n{match_txt}\n\n{tech_txt}"
        
        status_txt = f"完成！文件保存到 F:/vocal/output/\n报告包含: {', '.join(result.keys())}"
        
        return [
            voc_path,
            acc_path,
            shifted_path,
            full_analysis,
            "",
            status_txt
        ]
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        print(error_detail)
        return [None]*3 + [f"Error: {e}"]*2 + [str(e)]


def start_recording(duration, singer):
    global realtime_status
    realtime_status["running"] = True
    
    def record():
        try:
            realtime.start_recording(duration=duration if duration > 0 else None)
            while True:
                with realtime._lock:
                    if not realtime.is_recording:
                        break
                note = realtime.get_current_pitch()
                if note:
                    realtime_status["last_note"] = f"{note['note']} {note['freq']:.1f}Hz"
                time.sleep(0.1)
        except Exception as e:
            print(f"Recording error: {e}")
            realtime_status["running"] = False
    
    threading.Thread(target=record, daemon=True).start()
    return "Recording..."

def stop_recording(singer):
    global realtime_status
    realtime_status["running"] = False
    
    try:
        result = realtime.stop_recording(save_name=singer or f"rec_{int(time.time())}")
        
        if not result:
            return "Failed to stop recording"
        
        p = result.get('pitch', {})
        t = result.get('timbre', {})
        
        pitch_info = p
        if isinstance(p, dict):
            if 'error' in p:
                pitch_info = f"Error: {p['error']}"
            else:
                pitch_info = f"{p.get('mean', 0):.1f} Hz ({p.get('stability', 0):.0f}% stable)"
        
        return f"""Recording Done!
Duration: {result['duration']:.1f}s
Pitch: {pitch_info}
Voice: {t.get('voice_type', 'Unknown')}
Saved: {result['file']}"""
    except Exception as e:
        import traceback
        return f"Error: {e}\n{traceback.format_exc()}"

def get_status():
    return f"Current: {realtime_status['last_note']}" if realtime_status["running"] else "Ready"

def compare(s1, s2):
    if not s1 or not s2:
        return "Enter two names"
    r = timbre_analyzer.compare(s1, s2)
    if not r:
        return "Not found"
    return f"Similarity: {r['percent']:.1f}%"

def list_db():
    return "\n".join(timbre_analyzer.db.get('profiles', {}).keys()) or "Empty"


with gr.Blocks(title="Vocal AI Processor") as app:
    gr.Markdown(f"# Vocal AI Processor\n**Device**: {DEVICE_NAME}")
    
    with gr.Tab("File Processing"):
        with gr.Row():
            with gr.Column():
                f_in = gr.Audio(source="upload", type="filepath", label="Upload Audio")
                
                with gr.Row():
                    f_shift = gr.Slider(-12, 12, 0, step=1, label="Pitch Shift")
                    f_stems = gr.Checkbox(label="Save Stems (Drums/Bass/Other)", value=False)
                
                f_ana = gr.Checkbox(label="Analyze", value=True)
                f_sing = gr.Textbox(label="Singer Name (save to DB)")
                f_speech = gr.Textbox(label="Speech Sample Path (optional)", placeholder="Path to speech file for calibration")
                f_btn = gr.Button("Process", variant="primary")
            
            with gr.Column():
                f_voc = gr.Audio(label="Vocals", type="filepath")
                f_acc = gr.Audio(label="Accompaniment", type="filepath")
                f_shf = gr.Audio(label="Shifted", type="filepath")
        
        f_analysis = gr.Textbox(label="Analysis Result", lines=25)
        f_sta = gr.Textbox(label="Status")
        
        f_btn.click(
            process_file, 
            [f_in, f_shift, f_ana, f_sing, f_stems, f_speech], 
            [f_voc, f_acc, f_shf, f_analysis, f_sta, f_sta]
        )
    
    with gr.Tab("Realtime"):
        r_dur = gr.Number(label="Duration (0=unlimited)", value=10, precision=0)
        r_sing = gr.Textbox(label="Singer Name")
        r_start = gr.Button("Start Recording")
        r_stop = gr.Button("Stop & Analyze")
        r_stat = gr.Textbox(label="Status", value="Ready")
        r_res = gr.Textbox(label="Result", lines=8)
        
        r_start.click(start_recording, [r_dur, r_sing], r_stat)
        r_stop.click(stop_recording, [r_sing], r_res)
        
        refresh_btn = gr.Button("Refresh")
        refresh_btn.click(get_status, [], r_stat)
    
    with gr.Tab("Database"):
        d1 = gr.Textbox(label="Singer A")
        d2 = gr.Textbox(label="Singer B")
        cmp_btn = gr.Button("Compare")
        cmp_res = gr.Textbox(label="Result")
        cmp_btn.click(compare, [d1, d2], cmp_res)
        
        list_btn = gr.Button("List All")
        list_res = gr.Textbox(label="Database", lines=10)
        list_btn.click(list_db, [], list_res)

if __name__ == "__main__":
    app.launch(
        server_name="127.0.0.1",
        server_port=7860
    )
