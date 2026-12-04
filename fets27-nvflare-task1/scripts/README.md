# Scripts

The main user-facing entrypoints live in:

- `setup.sh`
- `setup.ps1`
- `python -m fets27_challenge.cli ...`

Organizer-side helpers in this folder:

- `prepare_partition_datalists.py` - builds the runtime `<data-root>/brain_tumor`
  layout from the released `FeTS++2027_Data_Manifest.csv` (official partition =
  `site_id_v1`, 24 clients; validation rows `-1` are ignored). It writes one
  `datalist/site-<id>.json` per site plus `site-All.json`, and holds out
  `--validation-count` labeled training cases as the shared local validation list
  because the released `validation/` split has no masks.

  ```bash
  python scripts/prepare_partition_datalists.py \
    --manifest /path/to/FeTS++2027_Data_Manifest.csv \
    --training-dir  /path/to/fets2027-data/training \
    --data-root     ./data/fets2027 \
    --validation-count 16
  ```

  Add `--file-mode copy` to copy NIfTI files into `brain_tumor/dataset/` instead of
  referencing them in place.


