"""Save/load logits for fusion.

TODO:
- Save to TSL_DATA_ROOT/logits/<pipeline>_<owner>_seed<n>_{val,test}_logits.npy
- Rows = tsl.data.load_split(split) order (sorted by video_id); columns = tsl.data.classes()
  order (sorted by gloss ID).
"""
