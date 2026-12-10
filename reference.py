"""Read a separate desktop checkpoint for comparison with the web experiment."""
import sys
from engine import main

if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("usage: python reference.py CHECKPOINT_DIRECTORY {probe,generate} [options]")
    main(sys.argv.pop(1))
