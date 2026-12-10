# FeTS++ 2027: Federated Tumor Segmentation and Classification Challenge

FeTS++ 2027 is the 2027 edition of the MICCAI Federated Tumor Segmentation challenge,
extended with a classification task and moved to NVIDIA FLARE. Participants do not design
new model architectures: the baseline models are locked, and the research surface is the
federated learning process itself — aggregation, client training behavior and client
selection. The cohort comes from the clinically acquired, multi-institutional BraTS 2025
Lighthouse data: 2,332 labelled training cases from 24 de-identified institutions and 395
unlabelled validation cases.

## Tasks

- **Task 1 — Federated brain tumor segmentation.** Predict the enhancing tumor (ET), tumor
  core (TC) and whole tumor (WT) regions. Evaluation covers Dice and normalised surface
  distance (NSD) together with a training-efficiency term; see *Metrics and ranking* below.
- **Task 2 — Federated brain tumor classification.** Distinguish glioma from meningioma with
  the same participant surface. The task metric is balanced accuracy at a fixed 0.5 threshold;
  see *Metrics and ranking* below.

Both tasks share the same cohort, the same cases and the same official federated partition
(`site_id_v1`, 24 clients), so results from the two tracks are directly comparable.

## Metrics and ranking (provisional)

The starter reports local scores. The official ranking formula is not final, and this
repository does not compute a ranking score yet.

- **Task 1 — segmentation.** The starter reports mean validation Dice across ET, TC and
  WT for each site, and the mean of those site scores for the cohort, evaluated with the
  best global checkpoint. NSD and the efficiency term are part of the
  challenge design but are **not measured by this code**. The provisional official ranking is a
  weighted combination of normalised Dice, normalised NSD and normalised efficiency, with the
  weights still being confirmed; the current proposal is on the
  [Task 1 page](https://www.synapse.org/Synapse:syn77257223/wiki/643245). The NSD and
  efficiency measurement code is pending.
- **Task 2 — classification.** The evaluator reports balanced accuracy at a fixed 0.5 threshold
  (the task metric), together with sensitivity, specificity and AUROC. The official Task 2
  ranking formula, including any efficiency term, will be announced on the
  [Task 2 page](https://www.synapse.org/Synapse:syn77257223/wiki/643566).

Until those are settled, treat the numbers printed by the starter as task-performance outputs,
not as a leaderboard score.

## Data

- **Training split:** 2,332 cases, four co-registered MRI modalities per case (`t1c`, `t1n`,
  `t2f`, `t2w`), one multi-class segmentation mask, and one classification label
  (1,311 glioma / 1,021 meningioma).
- **Validation split:** 395 cases with the four modalities only; ground truth is withheld and
  used for ranking by the organizers.
- **Official partition:** `site_id_v1` in the released manifest (institution level, 24
  clients). `site_id_v2` (26 clients) and `site_id_v3` (31 clients) are shipped for
  methodological study and are not used for the official ranking.
- **Access:** data are distributed through Synapse. Downloading requires a Synapse account,
  registration with the challenge as a team, and acceptance of the data use agreement;
  unauthenticated requests to the data entities return HTTP 403.
- **Local validation:** the validation split ships without ground truth, so both starter
  baselines hold out labelled training cases for local validation.

## Croissant dataset card

[`fetspp-2027-croissant-card.json`](fetspp-2027-croissant-card.json) is a machine-readable
description of the released dataset in Croissant 1.1 format. It covers the per-case manifest,
the training and validation archives, the image and mask FileSets, the splits, the
`site_id_v1` partitioning semantics, the meaning of every column, and the access requirements.
Each file object carries its size and checksum.

Hand the card to a coding agent and ask it to set up the data download and the data loader; it
names every file, column, split and access requirement, so the agent does not have to guess.

The card contains no credentials. Download with a Synapse personal access token:

```bash
pip install synapseclient
export SYNAPSE_AUTH_TOKEN="<your personal access token>"
python -c "import synapseclient; syn = synapseclient.login(); [print(syn.get(i)) for i in ('syn78870483', 'syn77950185', 'syn77571456')]"
```

Validate the card itself:

```bash
pip install mlcroissant
mlcroissant validate --jsonld fetspp-2027-croissant-card.json
```

Read the card with mlcroissant. The card's `contentUrl`s are the gated Synapse pages, so map
each file object to the file you downloaded; otherwise the reader fetches the landing page and
fails the checksum check:

```python
import itertools

import mlcroissant as mlc
import synapseclient

syn = synapseclient.login()
dataset = mlc.Dataset(
    "fetspp-2027-croissant-card.json",
    mapping={
        "manifest-csv": syn.get("syn78870483").path,
        # only needed for the `images` and `masks` record sets (~34 GB and ~5.5 GB)
        "training-archive": syn.get("syn77950185").path,
        "validation-archive": syn.get("syn77571456").path,
    },
)

print(dataset.metadata.name)
for record in itertools.islice(dataset.records("cases"), 3):
    print(record["cases/subject_id"])
```

The per-case index reads from `manifest-csv` alone; skip the two archives if you only need the
manifest columns.

## Repository layout

- `fets27-nvflare-task1/` — NVFLARE baseline for federated segmentation
- `fets27-nvflare-task2/` — NVFLARE baseline for federated classification
- `fetspp-2027-croissant-card.json` — Croissant dataset card

Each task directory has its own README covering environment setup, data layout, local runs
and submission packaging.

## Links

- Challenge website: <https://www.synapse.org/Synapse:syn77257223/wiki/643239>
- Challenge paper: <https://arxiv.org/abs/2610.18771v1>
- Original MICCAI challenge design document: <https://zenodo.org/records/19852083>

## Citation

```bibtex
@misc{tang2026federatedtumorsegmentationclassification,
  title={The Federated Tumor Segmentation and Classification (FeTS++) Challenge},
  author={Wenyi Tang and Carla Pitarch-Abaigar and Siddhesh Thakur and Verena Chung and
          Konstantinos Koukoutegos and Alexandros Karargyris and Holger R. Roth and Spyridon Bakas},
  year={2026},
  eprint={2610.18771},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  doi={10.48550/arXiv.2610.18771},
  url={https://arxiv.org/abs/2610.18771v1},
}
```

## Data use

The data are released for research use under the FeTS++ 2027 data usage agreement. See the
challenge rules at <https://www.synapse.org/Synapse:syn77257223/wiki/643240> for the citation
requirements and the terms that apply to derived work.
