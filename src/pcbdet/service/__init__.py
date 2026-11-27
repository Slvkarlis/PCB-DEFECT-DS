"""PCB Intelligence platform: analysis services built AROUND the existing models.

Rule: nothing here retrains or modifies a model. Each module wraps a frozen model (or a deterministic
algorithm), returns plain JSON-serialisable dicts, and says explicitly when it is not available
(model file missing) instead of failing or inventing a result.
"""
