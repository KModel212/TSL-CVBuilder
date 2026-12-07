"""Official signer-independent split from tsl_one_s_dataset.json (proposal 3.2).

TODO:
- Parse the JSON: gloss -> instances (video_id, split, region); build label index (184 classes).
- Expected: 3,327 train / 468 val / 357 test.
- Skip JSON entries with no file and files with no JSON entry; print their IDs once
  (record them in docs/data_check.md).
- Signer ID = filename prefix 01-29.
"""
