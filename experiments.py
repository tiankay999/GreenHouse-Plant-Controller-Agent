"""Testing and evaluation experiments (E1-E7).

Role in the agent architecture: **evaluation**. Runs seeded experiments
that measure the agent's performance and demonstrate the limitations of
table-driven agents: exhaustive start states, edge cases, missing table
entries, an unseen sensor value, partial observability, non-determinism
and state-space explosion. Every experiment writes a CSV to results/ and
a figure to figures/; the report takes all its numbers from those files.
Built in Phase 4.
"""
