"""Compatibility imports; main program and lab use the same resource checks."""
from src.core.resource_setup import (ResourceSetup, browse, directory, fingerprint,
    detect_format, inspect_resources, isolated_probe, probe_main, subprocess)

if __name__ == '__main__':
    probe_main()
