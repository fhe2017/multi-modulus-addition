r"""Train Cfg5: three seeds of the configuration that holds out two blocks of five consecutive moduli.

Cfg5 withholds 45--49 and 62--66 and trains the other 33 moduli, so every withheld modulus has withheld
neighbours on both sides and the curve has to interpolate through a gap rather than extrapolate beside a
hole.  Each number token still carries both roles, as in every configuration except CfgM.

There is no separate training code.  This calls train_Cfg123.py, which is the concurrent launcher, with the
configuration fixed to Cfg5; every argument is passed through, so --lanes, --steps, --resume and --force
behave as they do there.

    python scripts/train_Cfg5.py
    python scripts/train_Cfg5.py --resume          # continue a run already on disk
    python scripts/train_Cfg5.py --lanes 3 --steps 20000
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
cfg = Path(__file__).stem.rsplit("_", 1)[-1]          # train_Cfg5 -> Cfg5
sys.exit(subprocess.call([sys.executable, str(HERE / "train_Cfg123.py"), "--cfgs", cfg, *sys.argv[1:]],
                         cwd=str(HERE.parent)))

