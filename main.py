#!/usr/bin/env python3
"""Prompt Library CLI — entry point."""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from src.commands.cli import app

if __name__ == "__main__":
    app()
