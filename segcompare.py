"""Entry point: python segcompare.py --ref ... --test ... --mapping ..."""
import sys

from segcompare.cli import main

if __name__ == "__main__":
    sys.exit(main())
