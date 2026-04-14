# AI Meeting Bot

Real-time accessibility assistant that captures your screen + audio and lets you ask questions about what's happening. Built for blind and low-vision users to understand classroom presentations, meetings, and video calls.

## How it works

1. **Captures** a screenshot + audio every N seconds
2. **Saves all screenshots** taken during the session
3. **Expressive audio transcription** via Gemini — captures speech with tone/emotion annotations and ambient sounds
4. **Answers** come from Gemini with all screenshots and the full transcript as context

## Architecture

```
[Screen] → Eye (screenshot) ──┐
                               ├─→ All Observations
[Mic]   → Ear (ring buffer)  ──┘         ↓
                                    User Question → Answerer (Gemini, multimodal) → response
```

**Key files:**
- `eye.py` — screen capture
- `ear.py` — continuous audio recording + Gemini expressive transcription
- `bot.py` — orchestrator, capture loop, Q&A
- `web.py` — Flask web interface

## Setup

```bash
conda create -n screen-describer python=3.11 -y
conda activate screen-describer
pip install -r requirements.txt
```

Create a `.env` file:

```
GEMINI_API_KEY=your_key_here
```

On macOS, grant Terminal permissions for **Screen Recording** and **Microphone** in System Settings → Privacy & Security.

## Usage

### Web interface (recommended)

```bash
python web.py --interval 5
```

Opens at `http://localhost:5001`. Features:
- Chat interface for Q&A
- **Scenes panel** — click "Listening" to see captured scenes with AI descriptions
- **Live transcript** — running feed of all captured audio
- **About Me** — set personal context (e.g. "I am blind") sent with every question

### Terminal interface

```bash
python bot.py --interval 15
```

Commands at the `qa>` prompt: `help`, `latest`, `tail`, `show <id>`, `count`, `search <text>`, `save`, `quit`. Any other text is sent as a question to the AI with all screenshots and transcript as context.

## Options

| Flag | Default | Description |
|------|---------|-------------|
| `--interval` | 15 | Seconds between captures |
| `--window` | 20 | (legacy) Max observations window |
| `--port` | 5001 | Web server port (web.py only) |

## Logs

Each session creates a timestamped folder:

```
logs/2026-03-28_22-20-31/
├── scenes/
│   └── 0000_22-20-31/
│       ├── screenshot.png
│       └── transcript.txt
└── observations/
    └── 0001_22-20-31/
        ├── screenshot.png
        └── transcript.txt
```

All screenshots are saved in both observations and scenes folders.

## Cost

Since all screenshots and transcript are sent with each question, costs may be higher depending on session length. Use shorter intervals or fewer questions to manage costs.

## Models

Uses **Gemini 2.5 Flash** for all AI calls:
- Scene ingestion (multimodal, 1 image)
- Audio transcription (audio input)
- Retrieval planning (text-only)
- Question answering (multimodal, 1-3 images)
