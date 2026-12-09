"""The commands that build a run folder, stage by stage: the room's shell, the large and small items,
their models and poses, and the checks of the result.

Each module here reads its inputs from the run folder and writes its outputs back there, so any stage can be run
again alone. The algorithms themselves live in `aomma.stages`; these modules chain them, choose what to keep, and
record what they made.
"""
