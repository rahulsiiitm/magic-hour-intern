"""CLI entrypoint to launch Magic Hour Subtitle Studio web server."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from web.server import run_studio_server


def main():
    parser = argparse.ArgumentParser(description="Run Magic Hour Subtitle Studio web interface")
    parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Port number (default: 8080)")
    parser.add_argument("--job-timeout", type=float, default=1800,
                        help="Maximum seconds per running job, including startup (default: 1800)")
    args = parser.parse_args()

    run_studio_server(host=args.host, port=args.port, job_timeout_seconds=args.job_timeout)


if __name__ == "__main__":
    main()
