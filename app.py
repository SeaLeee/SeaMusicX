"""
SeaMusic - 五线谱识别与音乐生成 Web 应用
"""

import os
import uuid
import base64
from io import BytesIO
from flask import Flask, request, jsonify, send_file, send_from_directory
from flask_cors import CORS
import cv2
import numpy as np
from PIL import Image

from core.sheet_music_recognizer import SheetMusicRecognizer
from core.music_generator import MusicGenerator, get_instrument_code

# 创建 Flask 应用
app = Flask(__name__, static_folder='static', static_url_path='')
CORS(app)

# 配置
UPLOAD_FOLDER = os.environ.get('UPLOAD_FOLDER', 'uploads')
OUTPUT_FOLDER = os.environ.get('OUTPUT_FOLDER', 'outputs')
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB

# 确保目录存在
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# 允许的文件扩展名
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}


def allowed_file(filename: str) -> bool:
    """检查文件扩展名是否允许"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def generate_unique_id() -> str:
    """生成唯一 ID"""
    return str(uuid.uuid4())[:8]


def generate_jianpu(notes) -> dict:
    """
    生成简谱表示（用于调试）
    
    简谱规则：
    - 1-7 代表 do re mi fa sol la si
    - 数字上方加点表示高八度，下方加点表示低八度
    - 音符后的横线表示延长
    - 音符下方的横线表示缩短
    
    返回:
    - jianpu_text: 简谱文字
    - jianpu_detail: 详细信息
    """
    if not notes:
        return {'text': '(无音符)', 'detail': []}
    
    # MIDI音高到简谱的映射（C大调）
    # C=1, D=2, E=3, F=4, G=5, A=6, B=7
    note_to_jianpu = {0: '1', 2: '2', 4: '3', 5: '4', 7: '5', 9: '6', 11: '7'}
    
    jianpu_parts = []
    detail = []
    
    for note in notes:
        pitch = note.pitch
        duration = note.duration
        
        # 计算音符在八度内的位置
        octave = pitch // 12 - 1  # MIDI八度（C4=60, 所以60//12=5, octave=4）
        note_in_octave = pitch % 12
        
        # 获取简谱数字
        if note_in_octave in note_to_jianpu:
            jianpu_num = note_to_jianpu[note_in_octave]
        else:
            # 升降音：找最近的自然音
            for offset in [1, -1, 2, -2]:
                adj = (note_in_octave + offset) % 12
                if adj in note_to_jianpu:
                    jianpu_num = note_to_jianpu[adj]
                    if offset > 0:
                        jianpu_num = '#' + jianpu_num  # 升号
                    else:
                        jianpu_num = 'b' + jianpu_num  # 降号
                    break
            else:
                jianpu_num = '?'
        
        # 添加八度标记（以C4为中央八度）
        # C4 = 60, octave = 4
        if octave > 4:
            jianpu_num = jianpu_num + "'" * (octave - 4)  # 高八度用上点
        elif octave < 4:
            jianpu_num = jianpu_num + "," * (4 - octave)  # 低八度用下点
        
        # 添加时值标记
        duration_mark = ""
        if duration >= 4:
            duration_mark = "---"  # 全音符
        elif duration >= 2:
            duration_mark = "-"    # 二分音符
        elif duration >= 1:
            duration_mark = ""     # 四分音符
        elif duration >= 0.5:
            duration_mark = "_"    # 八分音符（下划线）
        else:
            duration_mark = "="    # 十六分音符
        
        jianpu_parts.append(jianpu_num + duration_mark)
        
        detail.append({
            'note': note.note_name,
            'pitch': pitch,
            'jianpu': jianpu_num,
            'duration': duration,
            'duration_name': get_duration_name(duration)
        })
    
    return {
        'text': ' '.join(jianpu_parts),
        'detail': detail
    }


def get_duration_name(duration: float) -> str:
    """获取时值名称"""
    if duration >= 4:
        return "全音符"
    elif duration >= 2:
        return "二分音符"
    elif duration >= 1:
        return "四分音符"
    elif duration >= 0.5:
        return "八分音符"
    elif duration >= 0.25:
        return "十六分音符"
    else:
        return "三十二分音符"


@app.route('/')
def index():
    """首页"""
    return send_from_directory('static', 'index.html')


@app.route('/health')
def health():
    """健康检查"""
    return jsonify({'status': 'healthy', 'service': 'SeaMusic'})


@app.route('/api/recognize', methods=['POST'])
def recognize_sheet_music():
    """
    识别五线谱图片
    
    接受:
    - multipart/form-data: 文件上传
    - application/json: base64 编码的图片
    
    返回:
    - 识别出的音符信息
    - 生成的音乐文件 URL
    """
    try:
        image = None
        
        # 处理文件上传
        if 'file' in request.files:
            file = request.files['file']
            if file.filename == '':
                return jsonify({'error': '没有选择文件'}), 400
            
            if not allowed_file(file.filename):
                return jsonify({'error': '不支持的文件格式'}), 400
            
            # 读取图片
            file_bytes = file.read()
            nparr = np.frombuffer(file_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # 处理 base64 编码的图片
        elif request.is_json:
            data = request.get_json()
            if 'image' not in data:
                return jsonify({'error': '请提供图片数据'}), 400
            
            # 解码 base64
            image_data = data['image']
            if ',' in image_data:
                image_data = image_data.split(',')[1]
            
            image_bytes = base64.b64decode(image_data)
            nparr = np.frombuffer(image_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        else:
            return jsonify({'error': '请提供图片'}), 400
        
        if image is None:
            return jsonify({'error': '无法读取图片'}), 400
        
        # 获取参数
        tempo = request.form.get('tempo', request.args.get('tempo', 120))
        instrument = request.form.get('instrument', request.args.get('instrument', 'piano'))
        output_format = request.form.get('format', request.args.get('format', 'both'))
        
        try:
            tempo = int(tempo)
        except ValueError:
            tempo = 120
        
        # 识别五线谱
        recognizer = SheetMusicRecognizer()
        notes = recognizer.recognize(image)
        
        # 生成唯一 ID
        unique_id = generate_unique_id()
        
        # 生成音乐
        generator = MusicGenerator(
            tempo=tempo,
            instrument=get_instrument_code(instrument) if isinstance(instrument, str) else int(instrument)
        )
        generator.add_notes_from_recognition(notes)
        
        # 生成简谱文本（用于调试）
        jianpu = generate_jianpu(notes)
        
        result = {
            'id': unique_id,
            'notes': [
                {
                    'pitch': note.pitch,
                    'note_name': note.note_name,
                    'duration': note.duration,
                    'position': {'x': note.x_position, 'y': note.y_position}
                }
                for note in notes
            ],
            'jianpu': jianpu,  # 简谱字符串
            'tempo': tempo,
            'instrument': instrument,
            'total_notes': len(notes),
            'files': {}
        }
        
        # 生成 MIDI 文件
        if output_format in ['midi', 'both']:
            midi_path = os.path.join(OUTPUT_FOLDER, f'{unique_id}.mid')
            generator.generate_midi(midi_path)
            result['files']['midi'] = f'/api/download/{unique_id}.mid'
        
        # 生成 WAV 文件
        if output_format in ['wav', 'both']:
            wav_path = os.path.join(OUTPUT_FOLDER, f'{unique_id}.wav')
            generator.generate_wav(wav_path)
            result['files']['wav'] = f'/api/download/{unique_id}.wav'
        
        # 生成可视化图片
        vis_image = recognizer.get_visualization(image)
        vis_path = os.path.join(OUTPUT_FOLDER, f'{unique_id}_visualization.png')
        cv2.imwrite(vis_path, vis_image)
        result['files']['visualization'] = f'/api/download/{unique_id}_visualization.png'
        
        return jsonify(result)
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/download/<filename>')
def download_file(filename):
    """下载生成的文件"""
    try:
        file_path = os.path.join(OUTPUT_FOLDER, filename)
        
        if not os.path.exists(file_path):
            return jsonify({'error': '文件不存在'}), 404
        
        # 确定 MIME 类型
        if filename.endswith('.mid'):
            mimetype = 'audio/midi'
        elif filename.endswith('.wav'):
            mimetype = 'audio/wav'
        elif filename.endswith('.png'):
            mimetype = 'image/png'
        else:
            mimetype = 'application/octet-stream'
        
        return send_file(
            file_path,
            mimetype=mimetype,
            as_attachment=request.args.get('download', 'false').lower() == 'true',
            download_name=filename
        )
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/stream/<filename>')
def stream_audio(filename):
    """流式播放音频"""
    try:
        file_path = os.path.join(OUTPUT_FOLDER, filename)
        
        if not os.path.exists(file_path):
            return jsonify({'error': '文件不存在'}), 404
        
        if filename.endswith('.wav'):
            return send_file(file_path, mimetype='audio/wav')
        elif filename.endswith('.mid'):
            return send_file(file_path, mimetype='audio/midi')
        else:
            return jsonify({'error': '不支持的音频格式'}), 400
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/instruments')
def list_instruments():
    """获取可用乐器列表"""
    from core.music_generator import INSTRUMENTS
    return jsonify({
        'instruments': [
            {'name': name, 'code': code}
            for name, code in sorted(INSTRUMENTS.items(), key=lambda x: x[1])
        ]
    })


@app.route('/api/generate', methods=['POST'])
def generate_from_notes():
    """
    从音符数据直接生成音乐
    
    接受 JSON:
    {
        "notes": [
            {"pitch": 60, "duration": 1.0},
            {"pitch": 62, "duration": 1.0}
        ],
        "tempo": 120,
        "instrument": "piano"
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'notes' not in data:
            return jsonify({'error': '请提供音符数据'}), 400
        
        notes_data = data['notes']
        tempo = data.get('tempo', 120)
        instrument = data.get('instrument', 'piano')
        output_format = data.get('format', 'both')
        
        # 创建生成器
        generator = MusicGenerator(
            tempo=tempo,
            instrument=get_instrument_code(instrument) if isinstance(instrument, str) else int(instrument)
        )
        
        # 添加音符
        current_time = 0
        for note_data in notes_data:
            pitch = note_data.get('pitch', 60)
            duration = note_data.get('duration', 1.0)
            start_time = note_data.get('start_time', current_time)
            velocity = note_data.get('velocity', 100)
            
            generator.add_note(pitch, duration, start_time, velocity)
            current_time = start_time + duration
        
        # 生成唯一 ID
        unique_id = generate_unique_id()
        
        result = {
            'id': unique_id,
            'tempo': tempo,
            'instrument': instrument,
            'total_notes': len(notes_data),
            'files': {}
        }
        
        # 生成文件
        if output_format in ['midi', 'both']:
            midi_path = os.path.join(OUTPUT_FOLDER, f'{unique_id}.mid')
            generator.generate_midi(midi_path)
            result['files']['midi'] = f'/api/download/{unique_id}.mid'
        
        if output_format in ['wav', 'both']:
            wav_path = os.path.join(OUTPUT_FOLDER, f'{unique_id}.wav')
            generator.generate_wav(wav_path)
            result['files']['wav'] = f'/api/download/{unique_id}.wav'
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/cleanup', methods=['POST'])
def cleanup_files():
    """清理旧文件（可选的维护端点）"""
    try:
        import time
        
        # 获取清理阈值（默认 1 小时）
        max_age = request.json.get('max_age', 3600) if request.is_json else 3600
        
        current_time = time.time()
        cleaned = 0
        
        for folder in [UPLOAD_FOLDER, OUTPUT_FOLDER]:
            if os.path.exists(folder):
                for filename in os.listdir(folder):
                    file_path = os.path.join(folder, filename)
                    if os.path.isfile(file_path):
                        file_age = current_time - os.path.getmtime(file_path)
                        if file_age > max_age:
                            os.remove(file_path)
                            cleaned += 1
        
        return jsonify({'cleaned': cleaned})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# 错误处理
@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': '文件太大，最大支持 16MB'}), 413


@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': '未找到请求的资源'}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({'error': '服务器内部错误'}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('DEBUG', 'false').lower() == 'true'
    app.run(host='0.0.0.0', port=port, debug=debug)
