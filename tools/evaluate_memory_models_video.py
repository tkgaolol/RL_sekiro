"""Evaluate the five memory models without a time limit; save every battle as MP4."""

import sys

from evaluate_memory_models import main


if __name__ == '__main__':
    raise SystemExit(main(['--no-time-limit', '--record-video', *sys.argv[1:]]))
