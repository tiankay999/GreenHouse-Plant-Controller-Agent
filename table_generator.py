"""Builds the agent's lookup table: the agent program in data form.

Role in the agent architecture: **agent program (design time)**. A
table-driven agent does no reasoning at run time, so all the "thinking"
happens here, before the agent ever runs. Three population strategies
are implemented and compared (built in Phase 2):

    1. manual_table()          hand-written rows for a mini greenhouse
    2. rule_based_table()      priority rules applied to all 288 states
    3. offline_search_table()  depth-limited search over a simulated copy of
                               the environment ("offline exploration")

Tables are dicts mapping a 5-tuple state to an action name, and are
saved to and loaded from JSON in tables/.
"""
