# 🎵 SeaMusic

五线谱识别与音乐生成 Web 应用 - 上传五线谱图片，自动识别并生成可播放的音乐文件。

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-3.0-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## ✨ 功能特点

- 📷 **图片上传**: 支持 PNG, JPG, JPEG, GIF, BMP, WebP 格式
- 🎼 **五线谱识别**: 使用计算机视觉技术自动识别五线谱和音符
- 🎵 **音乐生成**: 将识别的音符转换为可播放的音乐
- 🎹 **多种乐器**: 支持钢琴、吉他、小提琴、长笛等多种乐器音色
- 📥 **文件下载**: 生成 MIDI 和 WAV 格式文件供下载
- 🔊 **在线播放**: 直接在浏览器中播放生成的音乐
- 🖼️ **可视化**: 显示识别结果的可视化图像

## 🚀 快速开始

### 本地运行

1. **克隆项目**
```bash
git clone https://github.com/your-username/SeaMusic.git
cd SeaMusic
```

2. **创建虚拟环境**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

3. **安装依赖**
```bash
pip install -r requirements.txt
```

4. **运行应用**
```bash
python app.py
```

5. **访问应用**
打开浏览器访问 http://localhost:5000

### 环境变量

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `PORT` | 服务端口 | 5000 |
| `DEBUG` | 调试模式 | false |
| `UPLOAD_FOLDER` | 上传文件目录 | uploads |
| `OUTPUT_FOLDER` | 输出文件目录 | outputs |

## 🌐 部署到 Railway

### 方式一：通过 GitHub 部署

1. Fork 本项目到你的 GitHub 账户
2. 登录 [Railway](https://railway.app/)
3. 点击 "New Project" → "Deploy from GitHub repo"
4. 选择你 fork 的仓库
5. Railway 会自动检测并部署应用

### 方式二：通过 Railway CLI 部署

1. **安装 Railway CLI**
```bash
npm install -g @railway/cli
```

2. **登录 Railway**
```bash
railway login
```

3. **初始化项目**
```bash
railway init
```

4. **部署**
```bash
railway up
```

### Railway 配置

项目已包含以下配置文件：

- `railway.json` - Railway 部署配置
- `Procfile` - 进程定义文件
- `nixpacks.toml` - Nixpacks 构建配置

## 📖 API 文档

### POST /api/recognize

识别五线谱图片并生成音乐。

**请求参数：**
- `file`: 图片文件 (multipart/form-data)
- `tempo`: 速度 BPM (可选, 默认 120)
- `instrument`: 乐器名称 (可选, 默认 piano)
- `format`: 输出格式 midi/wav/both (可选, 默认 both)

**响应示例：**
```json
{
  "id": "abc12345",
  "notes": [
    {"pitch": 60, "note_name": "C4", "duration": 1.0, "position": {"x": 100, "y": 200}}
  ],
  "tempo": 120,
  "instrument": "piano",
  "total_notes": 10,
  "files": {
    "midi": "/api/download/abc12345.mid",
    "wav": "/api/download/abc12345.wav",
    "visualization": "/api/download/abc12345_visualization.png"
  }
}
```

### GET /api/download/{filename}

下载生成的文件。

**参数：**
- `download`: true/false - 是否强制下载 (可选)

### GET /api/instruments

获取可用乐器列表。

### POST /api/generate

从音符数据直接生成音乐。

**请求体：**
```json
{
  "notes": [
    {"pitch": 60, "duration": 1.0},
    {"pitch": 62, "duration": 1.0}
  ],
  "tempo": 120,
  "instrument": "piano"
}
```

## 🎹 支持的乐器

| 名称 | 代码 |
|------|------|
| 钢琴 | piano |
| 尼龙吉他 | nylon_guitar |
| 钢弦吉他 | steel_guitar |
| 小提琴 | violin |
| 中提琴 | viola |
| 大提琴 | cello |
| 长笛 | flute |
| 单簧管 | clarinet |
| 小号 | trumpet |
| 萨克斯 | saxophone |
| 音乐盒 | music_box |
| 颤音琴 | vibraphone |
| 马林巴 | marimba |
| 钢片琴 | celesta |

## 🛠️ 技术栈

- **后端**: Python, Flask, OpenCV, NumPy
- **音乐处理**: MIDIUtil, SciPy
- **前端**: HTML5, CSS3, JavaScript
- **部署**: Railway, Gunicorn

## 📁 项目结构

```
SeaMusic/
├── app.py                    # Flask 主应用
├── requirements.txt          # Python 依赖
├── Procfile                  # 进程定义
├── railway.json              # Railway 配置
├── nixpacks.toml            # Nixpacks 配置
├── core/
│   ├── __init__.py
│   ├── sheet_music_recognizer.py  # 五线谱识别模块
│   └── music_generator.py         # 音乐生成模块
├── static/
│   └── index.html           # 前端页面
├── uploads/                  # 上传文件目录
└── outputs/                  # 输出文件目录
```

## ⚠️ 注意事项

1. **图片质量**: 为获得最佳识别效果，请使用清晰的五线谱图片
2. **简单乐谱**: 当前版本对简单乐谱（单声部、无复杂符号）识别效果最佳
3. **文件清理**: 生成的文件会在服务器上临时存储，建议定期清理

## 🔮 未来计划

- [ ] 支持更复杂的乐谱识别（多声部、和弦等）
- [ ] 添加机器学习模型提高识别准确率
- [ ] 支持 MP3 格式输出
- [ ] 添加乐谱编辑功能
- [ ] 支持实时 MIDI 回放

## 📄 许可证

MIT License - 查看 [LICENSE](LICENSE) 文件了解详情

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

---

**Made with ❤️ by SeaMusic Team**
