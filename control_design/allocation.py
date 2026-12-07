"""Allocation for the selected hardware profile: [F, taux, tauy, tauz] -> 4 rotor speeds.
The math lives in hardware.py so tests can check every profile."""
from hardware import PROFILE, allocator, mixer

M = mixer(PROFILE)
allocate = allocator(PROFILE)
