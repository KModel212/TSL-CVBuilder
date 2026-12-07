# Data check (proposal 3.1)

## Mismatched clips

Local inspection found 4,152 MP4 files and 4,152 metadata instances across 184
classes. Equal totals hide the following filename mismatches.

JSON entries with no video file (4; all belong to training):

- `01_08_0266`
- `15_08_0267`
- `16_01_0020`
- `16_01_0028`

Video files with no JSON entry (4):

- `11_04_0134`
- `25_01_0028`
- `25_08_0277`
- `25_08_0278`

The shared manifest audit reports these IDs without relabeling files or dropping
metadata entries. Resolve the mismatch with the data owner. Any training-only
handling of unavailable files must be recorded separately; evaluation requires
every validation/test ID in the shared manifest.

## Split verification

On 7 December 2026, the user confirmed that the assignments in
`data/tsl_one_s_dataset.json` are the official signer-independent split:
3,327 train / 468 validation / 357 test. These assignments are frozen into
`data/manifests/evaluation-confirmed.json`. Every pipeline uses that shared
manifest for split membership, class indices and clip order; the JSON is the
versioned source metadata used during preparation.

The latest upstream loader exposes the filename prefix as `Clip.signer`.
The official split is signer-disjoint per sign: within a gloss, validation/test
signers are absent from that gloss's training set, while prefixes overlap across
different glosses. This is not globally unseen-signer evaluation. Scoring follows
the frozen assignments rather than reconstructing a split from prefixes.

New manifests record `official_split_verified: true` and the user confirmation
source when their metadata content matches the confirmed JSON. Other metadata
is not automatically confirmed. See [scoring rules](scoring.md) for the shared
evaluation protocol and how to regenerate a manifest after this correction.
