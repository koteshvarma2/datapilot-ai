"""
DataPilot AI — Single Command Launcher
Run with:  python run.py
"""

import os
import sys
import time
import signal
import shutil
import threading
import subprocess
import webbrowser
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "backend"
FRONTEND_DIR = ROOT / "frontend"
VITE_JS     = FRONTEND_DIR / "node_modules" / "vite" / "bin" / "vite.js"

BACKEND_PORT  = 8000
FRONTEND_PORT = 3000

# ─── Node / Python discovery ──────────────────────────────────────────────────
def find_node() -> str:
    """Return path to node.exe, checking common install locations."""
    candidates = [
        shutil.which("node"),
        r"C:\Program Files\nodejs\node.exe",
        r"C:\Program Files (x86)\nodejs\node.exe",
        str(Path.home() / "AppData" / "Roaming" / "nvm" / "current" / "node.exe"),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    return "node"          # fall back and hope it's on PATH

PYTHON = sys.executable
NODE   = find_node()

# ─── ANSI colours ─────────────────────────────────────────────────────────────
GRN  = "\033[92m"
CYN  = "\033[96m"
YLW  = "\033[93m"
RED  = "\033[91m"
DIM  = "\033[2m"
BOLD = "\033[1m"
RST  = "\033[0m"

def banner():
    os.system("cls" if os.name == "nt" else "clear")
    print(f"{CYN}{BOLD}")
    print("╔══════════════════════════════════════════════════════════════╗")
    print("║          DATAPILOT AI  ·  ENTERPRISE PLATFORM               ║")
    print("║   Universal Analytics · AutoML · Explainable AI · MLOps     ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print(RST)

def tag(label: str, msg: str, colour: str = GRN):
    print(f"  {colour}{BOLD}[{label}]{RST}  {msg}")

# ─── Log streaming ───────────────────────────────────────────────────────────
def stream_output(proc: subprocess.Popen, label: str, colour: str):
    """Read stdout/stderr from proc and print prefixed lines."""
    for raw in proc.stdout:                        # type: ignore[union-attr]
        line = raw.rstrip()
        if line:
            print(f"  {DIM}{colour}[{label}]{RST}{DIM}  {line}{RST}")

# ─── Backend launch ───────────────────────────────────────────────────────────
def start_backend() -> subprocess.Popen:
    tag("1/2", f"Starting FastAPI backend  →  http://localhost:{BACKEND_PORT}", CYN)
    env = os.environ.copy()
    proc = subprocess.Popen(
        [
            PYTHON, "-m", "uvicorn", "server:app",
            "--host", "0.0.0.0",
            "--port", str(BACKEND_PORT),
            "--reload",
        ],
        cwd=str(BACKEND_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    t = threading.Thread(target=stream_output, args=(proc, "BACKEND", CYN), daemon=True)
    t.start()
    return proc

# ─── Frontend launch ──────────────────────────────────────────────────────────
def start_frontend() -> subprocess.Popen:
    tag("2/2", f"Starting Vite frontend    →  http://localhost:{FRONTEND_PORT}", YLW)

    # Ensure node.exe directory is on PATH so vite can resolve plugins
    node_dir = str(Path(NODE).parent)
    env = os.environ.copy()
    env["PATH"] = node_dir + os.pathsep + env.get("PATH", "")

    if not VITE_JS.exists():
        print(f"\n  {RED}[ERROR]{RST}  vite not found at {VITE_JS}")
        print(f"          Run  cd frontend && npm install  then try again.\n")
        sys.exit(1)

    proc = subprocess.Popen(
        [NODE, str(VITE_JS)],
        cwd=str(FRONTEND_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    t = threading.Thread(target=stream_output, args=(proc, "FRONTEND", YLW), daemon=True)
    t.start()
    return proc

# ─── Health-check wait ────────────────────────────────────────────────────────
def wait_for_port(port: int, timeout: int = 30) -> bool:
    """Block until a local TCP port is accepting connections."""
    import socket
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return True
        except OSError:
            time.sleep(0.5)
    return False

# ─── Graceful shutdown ────────────────────────────────────────────────────────
procs: list[subprocess.Popen] = []

def shutdown(signum=None, frame=None):
    print(f"\n\n  {RED}[STOP]{RST}  Shutting down DataPilot AI…")
    for p in procs:
        try:
            p.terminate()
            p.wait(timeout=5)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
    print(f"  {GRN}[DONE]{RST}  All services stopped. Goodbye!\n")
    sys.exit(0)

signal.signal(signal.SIGINT,  shutdown)
signal.signal(signal.SIGTERM, shutdown)

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    banner()

    # Validate directories
    if not BACKEND_DIR.exists():
        print(f"  {RED}[ERROR]{RST}  backend/ folder not found at {BACKEND_DIR}\n")
        sys.exit(1)
    if not FRONTEND_DIR.exists():
        print(f"  {RED}[ERROR]{RST}  frontend/ folder not found at {FRONTEND_DIR}\n")
        sys.exit(1)

    # Launch services
    backend  = start_backend()
    procs.append(backend)
    time.sleep(1)                   # slight stagger so logs don't interleave badly

    frontend = start_frontend()
    procs.append(frontend)

    print()
    print(f"  {DIM}Waiting for services to be ready…{RST}")

    be_ok = wait_for_port(BACKEND_PORT,  timeout=40)
    fe_ok = wait_for_port(FRONTEND_PORT, timeout=40)

    print()
    print(f"  {'✅' if be_ok else '❌'}  Backend  API    →  http://localhost:{BACKEND_PORT}")
    print(f"  {'✅' if be_ok else '❌'}  Swagger  Docs   →  http://localhost:{BACKEND_PORT}/docs")
    print(f"  {'✅' if fe_ok else '❌'}  Frontend App    →  http://localhost:{FRONTEND_PORT}")
    print()

    if fe_ok:
        print(f"  {GRN}Opening browser…{RST}")
        time.sleep(1)
        webbrowser.open(f"http://localhost:{FRONTEND_PORT}")

    print(f"\n  {DIM}Press Ctrl+C to stop all services.{RST}\n")
    print("─" * 66)

    # Keep alive — check child processes every second
    while True:
        time.sleep(1)
        if backend.poll() is not None:
            print(f"\n  {RED}[WARN]{RST}  Backend exited unexpectedly (code {backend.returncode}).")
            shutdown()
        if frontend.poll() is not None:
            print(f"\n  {RED}[WARN]{RST}  Frontend exited unexpectedly (code {frontend.returncode}).")
            shutdown()


if __name__ == "__main__":
    main()

