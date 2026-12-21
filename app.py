"""Start Basira-Net Mission Control.

    python app.py                      # cameras 0 then 1, http://127.0.0.1:8000
    python app.py --offline            # never download models
    python app.py --camera 1           # try camera 1 first
    python app.py --help               # all options

Kept at the project root so the original `python app.py` (and
`uvicorn app:app`) keep working; the code lives in the basira/ package.
"""

from basira.server import app, main

__all__ = ["app", "main"]  # app: for `uvicorn app:app`

if __name__ == "__main__":
    raise SystemExit(main())
