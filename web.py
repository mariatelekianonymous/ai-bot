#!/usr/bin/env python3
"""Web chat interface for the meeting bot."""

import argparse
from flask import Flask, request, jsonify, render_template
from bot import MeetingBot

app = Flask(__name__)
bot = None

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/ask", methods=["POST"])
def ask():
    data = request.get_json()
    query = data.get("query", "").strip()
    profile = data.get("profile", "").strip()
    if not query:
        return jsonify({"error": "Empty query"}), 400

    # Try local commands first
    response = bot.handle_command(query)
    if response:
        return jsonify({"answer": response, "type": "command"})

    # Ask the AI with profile context
    answer = bot.ask(query, profile=profile)
    return jsonify({"answer": answer, "type": "ai"})

@app.route("/api/status")
def status():
    return jsonify({
        "observations": len(bot.records),
        "interval": bot.interval
    })

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=int, default=15)
    parser.add_argument("--port", type=int, default=5001)
    args = parser.parse_args()

    bot = MeetingBot(interval=args.interval)
    bot.start_session()

    print(f"Bot Active at http://localhost:{args.port}")
    print(f"Capture interval: {args.interval}s")
    app.run(host="0.0.0.0", port=args.port, debug=False)
