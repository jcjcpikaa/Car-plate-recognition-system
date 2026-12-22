"""Start GateLog: python main.py [photo]"""
import sys

try:
    from gatelog.gui.app import run
except ModuleNotFoundError as error:
    if error.name in ("numpy", "PIL"):
        sys.exit("GateLog needs NumPy and Pillow. Run this once:\n  py -3 -m pip install -r requirements.txt")
    raise

if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
