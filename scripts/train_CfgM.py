r"""Train CfgM: three seeds of the configuration with dedicated modulus tokens.

CfgM gives the modulus a token of its own, 81 + (m - 37) for m = 37..79, so that a number token is never
asked to serve as both an operand and a modulus.  All 43 moduli are trained and no token is barred, so the
only difference from Cfg3 is where the modulus is read from.  The comparison with Cfg3 is what separates
"the frequencies of a row are shaped by its roles" from "the frequencies are a property of the token".

There is no separate training code.  This calls train_Cfg123.py, which is the concurrent launcher, with the
configuration fixed to CfgM; every argument is passed through, so --lanes, --steps, --resume and --force
behave as they do there.

    python scripts/train_CfgM.py
    python scripts/train_CfgM.py --resume          # continue a run already on disk
    python scripts/train_CfgM.py --lanes 3 --steps 20000
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
cfg = Path(__file__).stem.rsplit("_", 1)[-1]          # train_CfgM -> CfgM
sys.exit(subprocess.call([sys.executable, str(HERE / "train_Cfg123.py"), "--cfgs", cfg, *sys.argv[1:]],
                         cwd=str(HERE.parent)))
