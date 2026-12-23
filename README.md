# Skywalk

<p align="center">
  <img src="skywalk/assets/skywalk.svg" alt="Skywalk icon" width="120">
</p>

Skywalk 是一个面向 Windows 的语音桌面助手：一个 Python 进程完成截屏、语音输入、DeepSeek 规划/决策/ASR、键鼠注入和安全门控。

## 安装

需要 Python 3.11+（Windows）。

```powershell
cd skywalk
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

设置 DeepSeek key：

```powershell
$env:DEEPSEEK_API_KEY = "sk-..."
```

## 运行

直接启动**连续语音**（默认 LIVE，边听边说边做）：

```powershell
.venv\Scripts\skywalk.exe
# 或（用系统 Python 装好后）：
skywalk
# 或双击 / 运行：
.\skywalk.cmd
```

常用用法：

```powershell
skywalk --dry-run                      # 只规划、不注入任何输入
skywalk --text "打开计算器按七"         # 单次文本任务
skywalk --voice-file request.wav       # 单次 WAV 语音任务
skywalk --max-edge 1280                # 截图长边（默认 1920，小字 grounding 更稳）
skywalk --history-turns 0              # 不给 planner 发跨任务历史
skywalk --tts off                      # 关闭语音播报（默认 deepseek:tts 流式朗读）
skywalk --tts-voice tide               # TTS 音色：stella（女声，默认）/ tide（男声）
skywalk --tts-volume 0.4               # TTS 播报音量 0-1（默认 0.5）
skywalk --no-bubble                    # 关闭右上角 Skywalk 悬浮控制窗
skywalk --provider openai-compatible:my-model --decider structured:openai-compatible:my-model
skywalk -- --no-tap --max-seconds 60   # `--` 之后的参数原样传给内部 `run`
```

## 打包单文件 exe

需要先安装构建依赖（PyInstaller）：

```powershell
.venv\Scripts\python -m pip install -e ".[dev,build]"
.\build_exe.cmd
```

产物是单文件 `dist\skywalk.exe`（约 25 MB，已包含 Python、Tkinter 气泡、mss、sounddevice/PortAudio 等运行库），可直接运行：

```powershell
$env:DEEPSEEK_API_KEY = "sk-..."
.\dist\skywalk.exe --version
.\dist\skywalk.exe                    # 默认启动连续语音循环和悬浮气泡
.\dist\skywalk.exe --dry-run --text "打开计算器按七"
```

打包配置在 `skywalk.spec`，入口脚本是 `packaging/entry.py`；动态加载的 decider/provider 模块通过 `collect_submodules("skywalk")` 全部收集。

首次双击 `skywalk.exe` 时如果环境变量里没有 `DEEPSEEK_API_KEY`，会弹出设置窗口要求输入一次 DeepSeek API Key，并保存到 `%USERPROFILE%\.skywalk\credentials.json`；之后双击无需再设置环境变量即可直接启动。环境变量里的 `DEEPSEEK_API_KEY` 仍然优先；删除 `credentials.json` 可重新触发输入窗口。

## 默认配置

首次运行会生成 `%USERPROFILE%\.skywalk\config.toml`（可用 `--config` 指定其他文件）：

```toml
data_dir = "<your-home>/.skywalk/data"
runs_dir = "<your-home>/.skywalk/runs"
max_edge = 1920
max_turns = 6
provider = "deepseek:deepseek-flash"
decider = "structured:deepseek:deepseek-flash"
stt = "deepseek:asr"
tts = "deepseek:tts"
tts_voice = "stella"
tts_volume = 0.5
bubble = true
```

- 任务库 `tasks.sqlite`、语音历史 `voice-history.json`、运行日志都在 `~/.skywalk/` 下
- 默认只保留 DeepSeek 全家桶（planner、structured decider、ASR、TTS）；也可接本地 OpenAI-compatible 服务（ollama / lmstudio / vllm）
- 语音播报：模型先 `say`（若模型没有先说话，执行动作前会自动播报“好的，我来处理。” / “Okay, starting.”）；`say` 和 `done` 摘要通过 DeepSeek WebSocket `/v1/tools/tts` 流式合成并播放；`--tts off` 可关闭
- 聊天模式：故事、笑话、自我介绍、翻译、知识问答等无需操作屏幕的请求会直接走纯文本回答，不截图、不点击、不把内容打进应用；回答生成过程中按句流式送入 TTS 和气泡，第一句生成完就开始播报，气泡里的回答会实时增长
- 悬浮控制窗：Skywalk 启动后默认显示在屏幕底部居中（任务栏上方），黑色圆角 ChatGPT 风格卡片（默认 920×270），作为运行状态标志
  - 底部输入行左侧显示 `Skywalk` 和 `● 监听中 / 执行中 / 语音已关 / 停止中`
  - 历史区同时显示用户输入（包括 ASR 识别结果和手动输入文本）和 Skywalk 的 TTS 朗读内容，按角色区分
  - 右侧历史记录滚动条，可上下滚动查看完整对话历史
  - 支持拖动窗口、右下角拖拽调整大小、右上角 `×` 停止 Skywalk
  - 自动记住上次的位置和大小（保存在数据目录 `bubble.json`）
  - 语音循环中提供 `语音 开/关` 按钮，可随时暂停/恢复麦克风监听
  - 提供 `打断` 按钮：停止当前任务和 TTS 播报、清空排队任务，但语音循环继续监听
  - 提供手动文本输入框，回车或点“发送”即可提交任务（语音关闭时也可用）
  - Agent 注入键鼠期间气泡自动点击穿透，不会挡住鼠标点击；其他时候可正常操作
  - 语音 barge-in：用户再次开口说话会停止当前 TTS 播放；播报过程中短促的附和语（如“嗯”“对”“好的”“继续”）由决策模型识别，不会被当成新任务，也不会打断播报；麦克风录入的 Skywalk 自身 TTS 回声会自动识别并忽略，避免播报中途自己停掉
  - `--no-bubble` 可关闭整个悬浮控制窗
- 音频/屏幕发送给 DeepSeek；不再弹出操作确认（`--no-confirm` 仍可传入但已无作用）
- 危险 shell 文本、启动另一个带关闭检查的 Agent 等硬性 deny 规则仍然生效
- 按 **Esc 两次**停止当前任务；循环空闲时 Esc 两次结束 Skywalk

## 代码结构

```
skywalk/
├─ cli.py             # Skywalk 入口：参数预设、配置生成、转交核心引擎
├─ core/              # 核心引擎：截屏、语音、规划、安全、执行
└─ __main__.py        # python -m skywalk
```

## 后续路线

- [ ] 托盘图标 / 简易控制窗口（Tkinter 或 PySide6）
- [ ] 可选 UIA 元素表（`uiautomation`），提升文件树/小控件 grounding，并支持 background 式操作
- [x] 裁剪未使用的 macOS/Linux/server/MCP 代码，减少依赖与包体（仅保留 Windows + DeepSeek/OpenAI-compatible + structured/local decider）
- [x] PyInstaller 单文件打包（`skywalk.spec` + `build_exe.cmd`，输出 `dist\skywalk.exe`）

## 许可证

本项目使用 MIT License，见 `LICENSE`。
