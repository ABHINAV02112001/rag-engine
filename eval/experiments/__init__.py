"""Ideas that were measured and not kept. They stay as the record of what was run.

Hybrid search, the reranker, the router, the answer verifier, parent/child chunks and the two
extra PDF parsers. Only the evaluation and its tests may import them: nothing under ``src/`` does,
and a test in tests/test_ingestion_parsers.py checks it. What each one scored, and why it was
dropped, is in eval/ablation.md and eval/bakeoff.md. Not every published number has a command that
regenerates it: see "The keep rule" in eval/notes/retrieval.md for rows 5, 7 and 8.
"""
