import os
import threading
import time
import base64
import requests
import json
import argparse
from datetime import datetime
from dotenv import load_dotenv
from ear import Ear
from eye import Eye

load_dotenv()

class MeetingBot:
    def __init__(self, interval=15, provider="gemini"):
        self.interval = interval
        self.provider = provider
        self.api_key = os.getenv("GEMINI_API_KEY") if provider == "gemini" else os.getenv("OPENAI_API_KEY")

        self.ear = Ear(api_key=self.api_key)
        self.eye = Eye()

        # Internal registry of observations (for tail, show, count)
        self.records = []
        # Q&A history (kept lightweight — text only, no images)
        self.qa_history = []
        self.lock = threading.Lock()

        # File logging — session folder with timestamp
        self.session_dir = os.path.join(
            "logs",
            datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        )
        os.makedirs(os.path.join(self.session_dir, "observations"), exist_ok=True)

    def start_session(self):
        """Background loop for eyes and ears."""
        def loop():
            record_id = 1
            last_grab = time.time()
            while True:
                path, png_bytes = self.eye.capture()
                # Grab all audio since the last grab, not just `interval` seconds
                now = time.time()
                grab_duration = min(now - last_grab, self.ear.buffer_seconds)
                grab_duration = max(grab_duration, self.interval)  # at least interval
                last_grab = now
                transcript = self.ear.listen_and_transcribe(duration=grab_duration)

                # Update local records
                ts = time.strftime("%H:%M:%S")
                ts_full = datetime.now().strftime("%H-%M-%S")
                with self.lock:
                    self.records.append({
                        "id": record_id,
                        "timestamp": ts,
                        "path": str(path),
                        "transcript": transcript,
                        "png_bytes": png_bytes
                    })

                # Log observation to disk
                obs_dir = os.path.join(self.session_dir, "observations", f"{record_id:04d}_{ts_full}")
                os.makedirs(obs_dir, exist_ok=True)
                with open(os.path.join(obs_dir, "screenshot.png"), "wb") as f:
                    f.write(png_bytes)
                with open(os.path.join(obs_dir, "transcript.txt"), "w") as f:
                    f.write(transcript)

                record_id += 1
                time.sleep(self.interval)

        threading.Thread(target=loop, daemon=True).start()

    # --- THE TOOLBOX COMMANDS ---
    def handle_command(self, raw):
        parts = raw.strip().split()
        if not parts: return ""
        cmd = parts[0].lower()

        if cmd == "help":
            return "\nCommands: help, latest, tail [n], show <id>, count, search <text>, save, quit"

        if cmd == "count":
            return f"Total observations: {len(self.records)}"

        if cmd == "latest":
            if not self.records: return "No observations yet."
            return json.dumps(self.records[-1], indent=2)

        if cmd == "show":
            if len(parts) < 2: return "Usage: show <id>"
            target = int(parts[1])
            match = next((r for r in self.records if r['id'] == target), None)
            return json.dumps(match, indent=2) if match else "ID not found."

        if cmd == "tail":
            n = int(parts[1]) if len(parts) > 1 else 5
            return "\n".join([f"{r['id']} | {r['timestamp']} | {r['path']}" for r in self.records[-n:]])

        if cmd == "search":
            query = " ".join(parts[1:]).lower()
            if not query: return "Usage: search <text>"
            matches = [str(r['id']) for r in self.records if query in r['transcript'].lower()]
            return f"Keyword found in IDs: {', '.join(matches)}" if matches else "No matches."

        if cmd == "save":
            return self.save_session()

        return None # Not a local command, pass to AI

    def save_session(self):
        if not os.path.exists("logs"): os.makedirs("logs")
        filename = f"logs/session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with self.lock:
            session_data = {
                "records": self.records,
                "qa_history": self.qa_history,
            }
            with open(filename, 'w') as f:
                json.dump(session_data, f, indent=2)
        return f"Saved session to {filename}"

    def ask(self, query, profile=""):
        """Smart ask: include all screenshots and transcript as context."""
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={self.api_key}"

        with self.lock:
            payload = self.build_answerer_payload(query, self.records, profile=profile, qa_history=self.qa_history)

        try:
            resp = requests.post(url, json=payload, timeout=60)
            data = resp.json()
            if 'candidates' not in data:
                return f"AI Error: {json.dumps(data, indent=2)}"
            answer = data['candidates'][0]['content']['parts'][0]['text']

            with self.lock:
                self.qa_history.append({"role": "user", "parts": [{"text": f"USER QUESTION: {query}"}]})
                self.qa_history.append({"role": "model", "parts": [{"text": answer}]})
            return answer
        except Exception as e:
            return f"AI Error: {e}"

    def build_answerer_payload(self, question, records, profile="", qa_history=None):
        """Build the Gemini API payload with all records."""
        contents = [
            {"role": "user", "parts": [{"text": ANSWERER_SYSTEM}]},
            {"role": "model", "parts": [{"text": "Understood. I will provide specific, concise visual descriptions."}]},
        ]

        # Add all records as context
        for i, record in enumerate(records):
            b64 = base64.b64encode(record["png_bytes"]).decode("utf-8")
            parts = [
                {"text": f"--- Observation {i+1} (t={record['timestamp']}) ---\nTranscript: {record['transcript']}"},
                {"inline_data": {"mime_type": "image/png", "data": b64}},
            ]
            contents.append({"role": "user", "parts": parts})
            contents.append({"role": "model", "parts": [{"text": "Noted."}]})

        # Add recent Q&A history for conversational continuity
        if qa_history:
            for turn in qa_history[-6:]:  # last 3 exchanges
                contents.append(turn)

        # The actual question
        q_text = f"USER QUESTION: {question}"
        if profile:
            q_text = f"[About the user: {profile}]\n\n{q_text}"
        contents.append({"role": "user", "parts": [{"text": q_text}]})

        return {"contents": contents}


ANSWERER_SYSTEM = """You are a visual accessibility assistant helping a blind user understand exactly what is shown on screen and heard in audio, with no assumptions.

RULES:
- Never assume a domain (e.g., Computer Science, lecture, presentation) unless the screenshot/transcript explicitly states it.
- If the screenshot includes text or labels, quote them exactly.
- If the transcript describes a topic, repeat that context; if not, do not invent topics.
- Prioritize exact visual detail: colors, positions, text, numbers, UI elements.
- Mention timeline order: oldest first, newest last, but emphasize the most recent observations for immediate questions.
- If someone is gesturing/pointing, describe what you can see and reference the object/location.
- Use transcript + current screenshots as the factual basis; do not hallucinate additional events.
- Keep it concise. 2-4 sentences unless the user asks for detail.
- If unsure, say "I don't know" or "cannot determine from current data."""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=int, default=15)
    args = parser.parse_args()

    bot = MeetingBot(interval=args.interval)
    bot.start_session()

    print(f"Bot Active. Interval: {args.interval}s. Type 'help' for commands.")

    while True:
        raw = input("qa> ").strip()
        if not raw: continue
        if raw.lower() in ["quit", "exit"]: break

        # Try local commands first
        response = bot.handle_command(raw)
        if response:
            print(f"\n{response}\n")
        else:
            # If not a command, it's a question for the AI
            print(f"\nBOT: {bot.ask(raw)}\n")
