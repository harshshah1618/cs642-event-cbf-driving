"""One driving stack, three separate layers, shared by every experiment.

    perception.py     sensing shared by all layers (259-dim observation only)
    safety_filter.py  Layer 1: limits what the driver asks for; decides nothing
    drivers.py        Layer 2: steering and throttle toward the target lane
    planner.py        Layer 3: when to ask, and what to do (lane choice, unusual objects)
    system.py         wires the layers together in a fixed order

Nothing in this package reads the simulator's object list, road graph or vehicle state.
"""
