#!/usr/bin/env python3
"""DialTom (ESC, MI, PFG). Prefer eval_dialtom_next_uttrance.py.

This filename still launches the DialTom next-utterance eval so earlier
commands keep working. Point --out-dir at outputs/counsel_tom to resume.
"""

from eval_dialtom_next_uttrance import main

if __name__ == "__main__":
    raise SystemExit(main())
