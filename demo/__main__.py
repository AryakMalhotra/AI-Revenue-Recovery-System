"""Start the demo:  python -m demo            (from the AI-Revenue-Manager folder, venv active)
Options:  --world A   use World A for the simulation tabs (fallback, decision 71)
          --respond-only   only the Respond tab and About and limits (decision 85)
          --port 8000      --no-browser"""
import argparse
import threading
import webbrowser


def main():
    ap = argparse.ArgumentParser(prog="python -m demo", description="AI Revenue Manager demo dashboard")
    ap.add_argument("--world", default="B", choices=["A", "B", "a", "b"])
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--respond-only", action="store_true", help="show only the Respond tab and About and limits")
    a = ap.parse_args()
    import uvicorn
    from .app import create_app
    app = create_app(a.world.upper(), respond_only=a.respond_only)
    url = f"http://127.0.0.1:{a.port}/"
    print(f"AI Revenue Manager demo, World {a.world.upper()}: open {url}  (Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
