# Data Notes

This repository does not ship real FeTS27 medical data.

Use `python -m fets27_classification.cli prepare-assets --data-root ./data/toy`
to create a tiny synthetic dataset for smoke tests.

For real runs, build the runtime data root from the released Task 2 files under
`fets2027-data/`:

```bash
python scripts/prepare_partition_datalists.py \
  --manifest /path/to/fets2027-data/FeTS++2027_Data_Manifest.csv \
  --training-dir /path/to/fets2027-data/training \
  --data-root ./data/fets2027_task2 \
  --validation-count 16
```

The helper reads the manifest's `subject_id`, `site_id_v1`, and `tumor_type`
(the official partition is `site_id_v1`, 24 sites shared with Task 1; validation
rows with `-1` are ignored), maps `glioma -> 0` and `meningioma -> 1`, and writes
`<data-root>/brain_tumor/datalist/site-<site_id_v1>.json` plus `site-All.json`.
Since the official validation labels are withheld, `--validation-count` labeled
training cases are held out and shared as the local validation list. It never
writes inside the source data tree; by default it references the four NIfTI
modalities in place. Add `--file-mode copy` to copy them into
`brain_tumor/dataset/` instead.

Classification cases use only `t1c`, `t1n`, `t2f`, and `t2w`; segmentation masks
are never read (the released validation split has none).
