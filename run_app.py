"""Start the local preview with the Python Protobuf runtime."""

import os
from pathlib import Path


def main():
    os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
    os.chdir(Path(__file__).resolve().parent)

    from streamlit.web.cli import main as streamlit

    streamlit([
        "run", "app.py", "--global.developmentMode=false", "--server.headless=true",
        "--server.address=127.0.0.1", "--server.port=8501", "--browser.gatherUsageStats=false",
    ], prog_name="streamlit")


if __name__ == "__main__":
    main()
