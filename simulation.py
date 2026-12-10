"""The main simulation loop that connects the agent to the environment.

Role in the agent architecture: **agent-environment loop**. Each tick:
environment percept -> agent.perceive -> agent.decide_action ->
agent.execute_action (which changes the environment). The loop stops at
the end of the episode or when the plant dies, and returns a result
dict with the performance measure and a trace. Built in Phase 3.
"""
