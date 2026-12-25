"""Start the local dashboard on the first free loopback port (Windows friendly)."""
from pathlib import Path
import os
import socket
import sys


def available_port() -> int:
    for port in range(8501, 8521):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            try:
                probe.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("Ports 8501–8520 are busy. Stop an earlier dashboard and retry.")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    port = available_port()
    print(f"Opening Iraq Smart Traffic at http://localhost:{port}", flush=True)
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", str(root / "app.py"), "--server.address", "127.0.0.1",
                "--server.port", str(port), "--server.headless", "false"]
    sys.exit(cli.main())
