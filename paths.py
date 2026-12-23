"""Where things live. Every path can be overridden with an environment variable.

FORGE_DIR       ANEMLL Forge checkout (Swift bridge to Core AI), see scripts/setup.sh
LUOKE_BENCH     luoke-bench checkout (voice sets + scorer) for eval/ and calibration, https://github.com/luokelabs/luoke-bench
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _p(env, default):
    return Path(os.path.expanduser(os.environ.get(env, str(default))))


FORGE = _p("FORGE_DIR", ROOT / "third_party/anemll-forge")
BRIDGE = FORGE / "coreai/swift_bridge"
BENCH_VOICE = _p("LUOKE_BENCH", ROOT / "third_party/luoke-bench") / "ime/voice"


def coreai_cache_dirs():
    """Core AI's compiled-program cache, one folder per macOS build (e.g. 26A434/python)."""
    base = Path.home() / "Library/Caches/coreai-cache"
    return sorted(p for p in base.glob("*/*") if p.is_dir()) if base.exists() else []
