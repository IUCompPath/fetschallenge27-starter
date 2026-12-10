# Scripts

The main user-facing entrypoints live in:

- `setup.sh`
- `setup.ps1`
- `python -m fets27_classification.cli ...`

Organizer-side helpers in this folder:

- `prepare_partition_datalists.py` - builds the runtime `<data-root>/brain_tumor`
  layout from the released Task 2 files under `fets2027-data/`. It reads the
  training partition from `FeTS++2027_Data_Manifest.csv` (`subject_id`,
  `site_id_v1`, `tumor_type`; legacy `ID,Site_ID,Label` CSVs also work), writes
  one `datalist/site-<id>.json` per training site plus `site-All.json`, and holds
  out `--validation-count` labeled training cases as the shared local validation
  list because the official validation labels are withheld.

  ```bash
  python scripts/prepare_partition_datalists.py \
    --manifest /path/to/fets2027-data/FeTS++2027_Data_Manifest.csv \
    --training-dir /path/to/fets2027-data/training \
    --data-root    ./data/fets2027_task2 \
    --validation-count 16
  ```

  Organizers evaluating the hidden split pass `--validation-labels-csv` and
  `--validation-dir` instead to embed the official validation list.

  Add `--file-mode copy` to copy the four modality NIfTI files into
  `brain_tumor/dataset/` instead of referencing them in place.
