r"""Train Cfg4: three seeds of the configuration whose number tokens are only trained as a modulus.

Cfg4 bars the tokens 45, 50, 55, 60, 65, 70, 75, 79 from the operand slots while still training them as
moduli, so that the operand rows of those tokens have to be learnt without ever being trained.  It holds out
no modulus: all 43 are trained.

There is no separate training code.  This calls train_Cfg123.py, which is the concurrent launcher, with the
configuration fixed to Cfg4; every argument is passed through, so --lanes, --steps, --resume and --force
behave as they do there.

    python scripts/train_Cfg4.py
    python scripts/train_Cfg4.py --resume          # continue a run already on disk
    python scripts/train_Cfg4.py --lanes 3 --steps 20000
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
cfg = Path(__file__).stem.rsplit("_", 1)[-1]          # train_Cfg4 -> Cfg4
sys.exit(subprocess.call([sys.executable, str(HERE / "train_Cfg123.py"), "--cfgs", cfg, *sys.argv[1:]],
                         cwd=str(HERE.parent)))
