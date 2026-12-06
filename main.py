"""Browser entry point for the Pygbag build."""

import asyncio

import pygame  # Pygbag scans this entry point to preload pygame-ce.

from game import run_game


asyncio.run(run_game())
