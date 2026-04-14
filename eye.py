#!/usr/bin/env python3
# Continuously captures full-screen screenshots..
import mss
import time
import os
from datetime import datetime
from PIL import Image
from io import BytesIO
from pathlib import Path

class Eye:
    def __init__(self, output_dir="screenshots"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def capture(self):
        with mss.mss() as sct:
            monitor = sct.monitors[0]
            raw = sct.grab(monitor)
            image = Image.frombytes("RGB", raw.size, raw.rgb)
            
            # Save to file
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_path = self.output_dir / f"screenshot_{timestamp}.png"
            image.save(file_path, format="PNG")
            
            # Return both the path and the raw bytes for the API
            buffer = BytesIO()
            image.save(buffer, format="PNG")
            return file_path, buffer.getvalue()
