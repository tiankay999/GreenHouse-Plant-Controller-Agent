"""The table-driven agent and the baseline agents it is compared against.

Role in the agent architecture: **agent (sensors -> agent program ->
actuators)**. TableDrivenAgent perceives a state, looks it up in a dict,
and executes the action found there; a missing state falls back to IDLE
and is counted as a table miss. Built in Phase 3 with the exact method
names required by the spec:

    __init__(self, lookup_table), perceive(self, percept),
    decide_action(self), execute_action(self, action)

RandomAgent and IdleAgent share the same interface and act as baselines.
"""
