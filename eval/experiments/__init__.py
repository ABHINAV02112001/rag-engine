"""Ideas that were measured and not kept. They stay so that every published result can be rerun.

Hybrid search, the reranker, the router, the answer verifier, parent/child chunks and the two
extra PDF parsers. Only the evaluation and its tests may import them: nothing under ``src/`` does,
and a test in tests/test_ingestion_parsers.py checks it. What each one scored, and why it was
dropped, is in eval/ablation.md and eval/bakeoff.md.
"""
