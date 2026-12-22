import pyc
import sys
from pathlib import Path

build = Path("/data/gpfs/projects/punim0011") / Path.home().name / "analysisg" / "anag-h100" / "pyc" / "build" / "pyc"
sys.path.append(str(build))

import main
main.pyc = pyc.pyc(str(build / "interface"))
main.dev_name = "./h100"
main.start(sys.argv[1])
