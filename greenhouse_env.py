"""Greenhouse environment simulator: the world the agent lives in.

Role in the agent architecture: **environment**. It holds the true world
state (soil moisture, temperature, humidity, time of day, water tank),
produces percepts for the agent's sensors, applies the agent's actions
(its actuators), runs the deterministic natural drift, and reports the
performance measure.

Main pieces (built in Phase 1):
    - IntEnums for each sensor: Moisture, Temperature, Humidity, TimeOfDay, Tank
    - ACTIONS: the six actuator commands
    - GreenhouseConfig: every tunable number (drift, effects, costs, episode length)
    - GreenhouseEnvironment: reset(), percept(), execute(action), performance()
"""
