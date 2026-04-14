#!/usr/bin/env python3
"""
Continuous audio recording with Gemini-based expressive transcription.

A background thread records audio into a ring buffer non-stop.
When listen_and_transcribe() is called, it grabs the last N seconds
and sends to Gemini for expressive captioning (emotions, sounds,
speaker diarization, ambient noise).
"""

import warnings
warnings.filterwarnings("ignore")
import sounddevice as sd
import numpy as np
import threading
import requests
import base64
import json
import wave
import os
from io import BytesIO


TRANSCRIPTION_PROMPT = """You are an expressive audio captioner for a blind accessibility system.

Transcribe this audio clip with rich detail. Include:
- **Emotions/tone**: Note tone in brackets, e.g. [excited], [sarcastic], [hesitant], [laughing]
- **Non-speech sounds**: [applause], [typing], [door closing], [coughing], [music playing], [silence]
- **Ambient context**: [background chatter], [echo suggesting large room], etc.

Format example:
[low background chatter]
[enthusiastic]: And THIS is where it gets interesting — look at the red line here.
[hesitant]: Um, is that... the same data from last week?
Exactly! [tapping on screen] Same dataset, completely different result.
[brief pause]

Rules:
- If there is no speech, describe what you DO hear (silence, music, typing, etc.)
- Keep it verbatim — don't summarize or paraphrase speech
- If audio is unclear, note [inaudible] rather than guessing
- Be concise with sound descriptions, verbose with speech"""


class Ear:
    def __init__(self, api_key=None, buffer_seconds=60):
        self.api_key = api_key
        self.fs = 16000
        self.log_path = "logs/transcript.txt"
        if not os.path.exists("logs"):
            os.makedirs("logs")

        # Ring buffer: holds last buffer_seconds of audio
        self.buffer_seconds = buffer_seconds
        self.buffer = np.zeros(self.fs * buffer_seconds, dtype=np.float32)
        self.write_pos = 0
        self.lock = threading.Lock()

        # Start continuous recording
        self._start_stream()
        print("Ear ready (Gemini audio transcription)")

    def _find_builtin_mic(self):
        devices = sd.query_devices()
        for i, dev in enumerate(devices):
            if "Microphone" in dev['name'] and dev['max_input_channels'] > 0:
                return i
        return 1

    def _audio_callback(self, indata, frames, time_info, status):
        audio = indata[:, 0]
        n = len(audio)
        with self.lock:
            buf_len = len(self.buffer)
            end = self.write_pos + n
            if end <= buf_len:
                self.buffer[self.write_pos:end] = audio
            else:
                first = buf_len - self.write_pos
                self.buffer[self.write_pos:] = audio[:first]
                self.buffer[:n - first] = audio[first:]
            self.write_pos = end % buf_len

    def _start_stream(self):
        mic_id = self._find_builtin_mic()
        self.stream = sd.InputStream(
            samplerate=self.fs,
            channels=1,
            dtype='float32',
            device=mic_id,
            callback=self._audio_callback,
            blocksize=1024,
        )
        self.stream.start()

    def _get_last_n_seconds(self, seconds):
        n_samples = int(seconds * self.fs)
        with self.lock:
            buf_len = len(self.buffer)
            n_samples = min(n_samples, buf_len)
            start = (self.write_pos - n_samples) % buf_len
            if start < self.write_pos:
                return self.buffer[start:self.write_pos].copy()
            else:
                return np.concatenate([
                    self.buffer[start:],
                    self.buffer[:self.write_pos]
                ]).copy()

    def _audio_to_wav_b64(self, audio):
        """Convert float32 numpy audio to base64-encoded WAV."""
        buf = BytesIO()
        with wave.open(buf, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(self.fs)
            wf.writeframes((audio * 32767).astype(np.int16).tobytes())
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def listen_and_transcribe(self, duration=10):
        """Grab last `duration` seconds and send to Gemini for expressive transcription."""
        audio = self._get_last_n_seconds(duration)

        # Skip if audio is essentially silence
        if np.max(np.abs(audio)) < 0.01:
            return "[silence]"

        wav_b64 = self._audio_to_wav_b64(audio)

        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={self.api_key}"
        payload = {
            "contents": [{
                "role": "user",
                "parts": [
                    {"text": TRANSCRIPTION_PROMPT},
                    {"inline_data": {"mime_type": "audio/wav", "data": wav_b64}},
                ]
            }],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 500}
        }

        try:
            resp = requests.post(url, json=payload, timeout=30)
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"].strip()

            if text:
                with open(self.log_path, "a") as f:
                    f.write(text + "\n")
                return text
            return "[no speech detected]"
        except Exception as e:
            return f"[transcription error: {e}]"
