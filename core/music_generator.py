"""
音乐生成模块
将识别出的音符转换为 MIDI 和音频文件
"""

import os
import struct
import wave
import math
from typing import List, Optional
from midiutil import MIDIFile
from dataclasses import dataclass


@dataclass
class NoteData:
    """音符数据"""
    pitch: int          # MIDI 音高 (0-127)
    duration: float     # 持续时间（以拍为单位）
    start_time: float   # 开始时间（以拍为单位）
    velocity: int = 100 # 力度 (0-127)


class MusicGenerator:
    """音乐生成器"""
    
    def __init__(self, tempo: int = 120, instrument: int = 0):
        """
        初始化音乐生成器
        
        Args:
            tempo: 速度（每分钟拍数）
            instrument: MIDI 乐器编号 (0-127)
                0 = 钢琴, 24 = 尼龙吉他, 40 = 小提琴, 73 = 长笛
        """
        self.tempo = tempo
        self.instrument = instrument
        self.notes: List[NoteData] = []
    
    def add_note(self, pitch: int, duration: float, start_time: float, velocity: int = 100):
        """添加音符"""
        note = NoteData(
            pitch=pitch,
            duration=duration,
            start_time=start_time,
            velocity=velocity
        )
        self.notes.append(note)
    
    def add_notes_from_recognition(self, recognized_notes: List, note_gap: float = 0.0):
        """
        从识别结果添加音符
        
        Args:
            recognized_notes: 识别出的音符列表
            note_gap: 音符之间的间隔（以拍为单位）
        """
        current_time = 0.0
        
        for note in recognized_notes:
            if hasattr(note, 'pitch') and hasattr(note, 'duration'):
                self.add_note(
                    pitch=note.pitch,
                    duration=note.duration,
                    start_time=current_time,
                    velocity=100
                )
                current_time += note.duration + note_gap
    
    def generate_midi(self, output_path: str) -> str:
        """
        生成 MIDI 文件
        
        Args:
            output_path: 输出文件路径
            
        Returns:
            生成的文件路径
        """
        # 确保目录存在
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        
        # 创建 MIDI 文件
        midi = MIDIFile(1)  # 单轨道
        track = 0
        channel = 0
        time = 0
        
        # 设置速度
        midi.addTempo(track, time, self.tempo)
        
        # 设置乐器
        midi.addProgramChange(track, channel, time, self.instrument)
        
        # 添加音符
        for note in self.notes:
            midi.addNote(
                track=track,
                channel=channel,
                pitch=note.pitch,
                time=note.start_time,
                duration=note.duration,
                volume=note.velocity
            )
        
        # 如果没有音符，添加一个默认音符
        if not self.notes:
            # 添加一个简单的 C 大调音阶作为示例
            default_notes = [60, 62, 64, 65, 67, 69, 71, 72]  # C4 到 C5
            for i, pitch in enumerate(default_notes):
                midi.addNote(track, channel, pitch, i, 1, 100)
        
        # 写入文件
        with open(output_path, 'wb') as f:
            midi.writeFile(f)
        
        return output_path
    
    def generate_wav(self, output_path: str, sample_rate: int = 44100) -> str:
        """
        生成 WAV 音频文件（使用简单的正弦波合成）
        
        Args:
            output_path: 输出文件路径
            sample_rate: 采样率
            
        Returns:
            生成的文件路径
        """
        # 确保目录存在
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        
        # 计算每拍的秒数
        seconds_per_beat = 60.0 / self.tempo
        
        # 计算总时长
        if self.notes:
            max_end_time = max(n.start_time + n.duration for n in self.notes)
        else:
            max_end_time = 4.0  # 默认 4 拍
        
        total_seconds = max_end_time * seconds_per_beat + 0.5  # 加一点尾音
        total_samples = int(total_seconds * sample_rate)
        
        # 创建音频缓冲区
        audio_buffer = [0.0] * total_samples
        
        # 如果没有音符，生成默认音阶
        notes_to_render = self.notes if self.notes else self._get_default_notes()
        
        # 为每个音符生成波形
        for note in notes_to_render:
            frequency = self._midi_to_frequency(note.pitch)
            start_sample = int(note.start_time * seconds_per_beat * sample_rate)
            duration_samples = int(note.duration * seconds_per_beat * sample_rate)
            
            # 确保有足够的采样点
            if duration_samples == 0:
                duration_samples = int(0.5 * sample_rate)  # 至少 0.5 秒
            
            # 生成带包络的波形
            for i in range(duration_samples):
                if start_sample + i < total_samples:
                    t = i / sample_rate
                    note_progress = i / duration_samples  # 音符播放进度
                    
                    # ADSR 包络
                    envelope = self._calculate_envelope(
                        i, duration_samples, sample_rate
                    )
                    
                    # 生成带有泛音的波形（传入进度用于泛音衰减）
                    sample = self._generate_rich_waveform(frequency, t, note_progress)
                    
                    # 应用包络和音量
                    amplitude = (note.velocity / 127.0) * 0.5
                    audio_buffer[start_sample + i] += sample * envelope * amplitude
        
        # 归一化
        max_amplitude = max(abs(s) for s in audio_buffer) if audio_buffer else 1.0
        if max_amplitude > 0:
            audio_buffer = [s / max_amplitude * 0.9 for s in audio_buffer]
        
        # 写入 WAV 文件
        with wave.open(output_path, 'w') as wav_file:
            wav_file.setnchannels(1)  # 单声道
            wav_file.setsampwidth(2)  # 16-bit
            wav_file.setframerate(sample_rate)
            
            # 转换为 16-bit 整数
            for sample in audio_buffer:
                packed = struct.pack('<h', int(sample * 32767))
                wav_file.writeframes(packed)
        
        return output_path
    
    def _get_default_notes(self) -> List[NoteData]:
        """获取默认音符（C 大调音阶）"""
        default_pitches = [60, 62, 64, 65, 67, 69, 71, 72]  # C4 到 C5
        return [
            NoteData(pitch=p, duration=1.0, start_time=i * 1.0, velocity=90)
            for i, p in enumerate(default_pitches)
        ]
    
    def _midi_to_frequency(self, midi_note: int) -> float:
        """将 MIDI 音符转换为频率"""
        return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))
    
    def _calculate_envelope(self, sample_index: int, total_samples: int, 
                           sample_rate: int) -> float:
        """计算 ADSR 包络 - 模拟钢琴的自然衰减"""
        # 钢琴特点：快速起音，较长的自然衰减
        attack_time = 0.005   # 5ms - 快速起音
        decay_time = 0.3      # 300ms - 初始衰减
        sustain_level = 0.4   # 较低的持续音量
        release_time = 0.2    # 200ms - 释放
        
        attack_samples = int(attack_time * sample_rate)
        decay_samples = int(decay_time * sample_rate)
        release_samples = int(release_time * sample_rate)
        
        # 确保不会除以零
        if attack_samples == 0:
            attack_samples = 1
        if decay_samples == 0:
            decay_samples = 1
        if release_samples == 0:
            release_samples = 1
        
        if sample_index < attack_samples:
            # Attack - 快速上升
            return sample_index / attack_samples
        elif sample_index < attack_samples + decay_samples:
            # Decay - 使用指数衰减更自然
            decay_progress = (sample_index - attack_samples) / decay_samples
            return 1.0 - (1.0 - sustain_level) * (1 - math.exp(-3 * decay_progress))
        elif sample_index < total_samples - release_samples:
            # Sustain - 缓慢衰减
            sustain_progress = (sample_index - attack_samples - decay_samples) / max(1, total_samples - attack_samples - decay_samples - release_samples)
            return sustain_level * math.exp(-0.5 * sustain_progress)
        else:
            # Release - 平滑释放
            release_progress = (sample_index - (total_samples - release_samples)) / release_samples
            current_level = sustain_level * 0.3  # 释放时的起始音量
            return current_level * (1.0 - release_progress)
    
    def _generate_rich_waveform(self, frequency: float, t: float, note_progress: float = 0) -> float:
        """生成带有泛音的波形（模拟钢琴音色）
        
        Args:
            frequency: 基频
            t: 时间（秒）
            note_progress: 音符播放进度 (0-1)，用于模拟泛音随时间衰减
        """
        # 钢琴的泛音结构 - 高次泛音随时间衰减更快
        harmonic_decay = math.exp(-2 * note_progress)  # 泛音衰减因子
        
        # 基频
        fundamental = math.sin(2 * math.pi * frequency * t)
        
        # 泛音（钢琴特征）- 使用递减的振幅
        harmonic2 = 0.4 * harmonic_decay * math.sin(2 * math.pi * frequency * 2 * t)
        harmonic3 = 0.2 * harmonic_decay * math.sin(2 * math.pi * frequency * 3 * t)
        harmonic4 = 0.1 * harmonic_decay * math.sin(2 * math.pi * frequency * 4 * t)
        harmonic5 = 0.05 * harmonic_decay * math.sin(2 * math.pi * frequency * 5 * t)
        
        # 添加轻微的次谐波，增加温暖感
        sub_harmonic = 0.1 * math.sin(2 * math.pi * frequency * 0.5 * t)
        
        total = fundamental + harmonic2 + harmonic3 + harmonic4 + harmonic5 + sub_harmonic
        
        # 归一化
        return total / 1.85
    
    def clear_notes(self):
        """清除所有音符"""
        self.notes = []
    
    def set_tempo(self, tempo: int):
        """设置速度"""
        self.tempo = tempo
    
    def set_instrument(self, instrument: int):
        """设置乐器"""
        self.instrument = max(0, min(127, instrument))


# 常用乐器映射
INSTRUMENTS = {
    'piano': 0,
    'acoustic_grand_piano': 0,
    'bright_acoustic_piano': 1,
    'electric_grand_piano': 2,
    'honky_tonk_piano': 3,
    'electric_piano_1': 4,
    'electric_piano_2': 5,
    'harpsichord': 6,
    'clavinet': 7,
    'celesta': 8,
    'glockenspiel': 9,
    'music_box': 10,
    'vibraphone': 11,
    'marimba': 12,
    'xylophone': 13,
    'tubular_bells': 14,
    'dulcimer': 15,
    'nylon_guitar': 24,
    'steel_guitar': 25,
    'jazz_guitar': 26,
    'clean_guitar': 27,
    'violin': 40,
    'viola': 41,
    'cello': 42,
    'contrabass': 43,
    'flute': 73,
    'piccolo': 72,
    'clarinet': 71,
    'oboe': 68,
    'trumpet': 56,
    'trombone': 57,
    'tuba': 58,
    'saxophone': 65,
}


def get_instrument_code(name: str) -> int:
    """获取乐器代码"""
    return INSTRUMENTS.get(name.lower(), 0)
