#!/usr/bin/env python3
"""DialTom (ESC, MI, PFG). Prefer eval_dialtom_tom.py.

This filename still launches the DialTom mental-state eval so earlier commands
keep working. Results stay in outputs/counsel_tom.
"""

from eval_dialtom_tom import main

if __name__ == "__main__":
    raise SystemExit(main())
