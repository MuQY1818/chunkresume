"""Progress regression in thirty lines, and how ChunkResume removes it.

A one-dimensional arm follows its command four steps late, as a position-controlled
actuator does. The policy plans a straight path to the goal starting from the
measured arm, so every new chunk starts four steps behind the command. Restarting
each chunk at its first action moves the command back at every switch.

    python examples/quickstart.py
"""

import numpy as np

from chunkresume import ChunkResume, FixedHorizon

LAG, GOAL, CHUNK = 4, 300, 50


def episode(executor) -> int:
    commands = [0.0] * LAG
    executor.reset()
    for t in range(2000):
        arm = commands[-LAG]  # where the arm is: the command of LAG steps ago
        action = executor.step(lambda arm=arm: np.minimum(arm + np.arange(CHUNK), GOAL)[:, None], measured=np.array([arm]))
        commands.append(float(action[0]))
        if commands[-LAG] >= GOAL:
            return t + 1


for name, executor in [
    ("restart, query every 10 steps", FixedHorizon(10)),
    ("restart, query every 50 steps", FixedHorizon(50)),
    # c=0 switches at every query: the plan of this toy policy never changes, so the default c=6 would
    # simply keep the first chunk. On a real policy keep the default.
    ("ChunkResume, query every 10 steps", ChunkResume(10, motion_unit=1.0, c=0)),
]:
    steps = episode(executor)
    print(f"{name:36s} {steps:4d} steps   {executor.n_queries:3d} queries")

print()
print(executor.summary())  # what ChunkResume found: switches, regression and lag
