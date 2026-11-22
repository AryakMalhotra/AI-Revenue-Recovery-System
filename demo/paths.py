"""Where things are. The demo imports the simulator as a library (decision 75); sim modules use
paths relative to the simulator folder, so the demo works with that folder as its working directory."""
import os
import sys

DEMO = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(DEMO)
SIM = os.path.join(ROOT, "simulator")
ASSETS = os.path.join(DEMO, "assets")
DATA = os.path.join(DEMO, "data")          # demo database (gitignored, rebuilt from seeds)


def enter_simulator():
    """Make `import sim` work and run from the simulator folder. Safe to call more than once."""
    if SIM not in sys.path:
        sys.path.insert(0, SIM)
    if os.path.abspath(os.getcwd()) != SIM:
        os.chdir(SIM)


def asset(name):
    return os.path.join(ASSETS, name)
