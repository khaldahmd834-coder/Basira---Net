"""Rebuild the offline face cache:  python face_engine.py --rebuild

Kept at the project root so the original command keeps working; the code
lives in basira/face_engine.py.
"""

from basira.face_engine import main

if __name__ == "__main__":
    raise SystemExit(main())
