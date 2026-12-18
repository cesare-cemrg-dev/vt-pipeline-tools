# vt-pipeline-tools

Helper scripts written while learning the cemrg-bivbuilder pipeline (Stanford VT data).
Run them in the `cemrg-bivbuilder` conda env. Repo: `cesare-cemrg-dev/vt-pipeline-tools` (private).

## Arm 1 (anatomy) pipeline: run_anatomy.sh

```
run_anatomy.sh -r ROOT -p PID [--cine-dir DIR] [--from STEP] [--to STEP] [--min-wall 1.5]
```

Runs the anatomy arm for one patient, with the checks and fixes below between the bivbuilder steps.
Needs `smooth.padding: 10` in `ROOT/config.yaml` (the script stops if it is below 5).

| Step | What runs | Stops when |
|---|---|---|
| stage | `config init`; copies `<PID>_SAX/2CH/4CH.nii.gz` from `--cine-dir` | padding < 5, images missing |
| flip | `check_sax_flip.py`, then `config set flip_sax` | CHECK BY EYE or INPUT ERROR |
| segment | `bivbuilder-anatomy segment --force` (CardioForm; full output in `anatomy/segment_output.txt`) | CardioForm fails (the stop gives the labels of its 2D segmentations, e.g. a 2CH view without atrium) |
| labels | `check_lv_labels.py` (writes the patient label file if needed) | CHECK BY EYE, patient file disagrees |
| gaps | `close_chamber_gaps.py` (applies bridges; reports missing vessels; a gap > 10 mm is a WARNING, no valve there) | |
| refine | `bivbuilder-anatomy refine --force`, `labels refined` | no valve at all |
| shell | `shell_repair.py` on the refined seg (tunnels cut, or capped where the base is outside the SAX stack; warns "base reconstructed" when >= 3 % of the heart is outside the stack); keeps `_refined_noshell.nii.gz` | no refined seg / repair failed |
| smooth | `smooth_aligned.py` (axis-aligned, true spacing); keeps `_smooth_original.nrrd`. Runs the segsmooth loop on the GPU (`SEGTOOLS_SMOOTH_DEVICE=cuda`, set by the script; needs torch in the segtools venv, else a `Warning` and the CPU, same result; `SEGTOOLS_SMOOTH_DEVICE=cpu` forces the CPU) | no output |
| walls | `fix_thin_walls.py --fin 1.0` + `solid_topology.py`; if not clean, again at 2.0 mm (`FIN=0` turns fin removal off) | still not clean |
| mesh | `bivbuilder-anatomy mesh --force` + `mesh_topo_check.py`; if not clean, `fix_pinch_tets.py` (loose pieces of <= 2 tets at pinch vertices) and check again; then, if still not clean, walls + mesh again at 2.0 mm. The summary says how many tets were re-tagged | still not clean (defects saved as `heart_mesh/<PID>_defects.vtk`) |
| valves | missing valves removed from MODEL in a patient `mesh_labels.yaml` | |
| model | `model --force`, `world --force`, `mesh_topo_check.py` | model not clean, world check failed |

After a stop: fix the problem, then run again with `--from <step>`. Log: `<PID>/anatomy/pipeline_log.txt`; one line per step: `<PID>/anatomy/pipeline_summary.txt`.
Needs pycemrg-image-analysis with the `relabel_image` fix (fork `main`, PR #1), else a case without Ao/PA gets wrong valve tags.

### Many patients

```
run_anatomy_batch.sh -r ROOT --cine-base DIR [-j 3] [--sync-to user@host:/path] [PID ...]
anatomy_report.sh ROOT          # one line per patient: status, flip, missing valves, min wall, world check, stop reason
sync_case.sh ROOT PID user@host:/path [--keep]
```

`--cine-base` holds one folder per patient (`<PID>/<PID>_SAX.nii.gz`, `_2CH`, `_4CH`). Each patient needs about 40 min and 1.5 GB.
With `--sync-to`, every patient that finishes cleanly is copied to the remote folder, checked (checksum), and deleted locally except its log and summary. A stopped patient stays local, to fix and resume with `--from`.
Do not edit `run_anatomy.sh` in place while a batch runs (bash reads the file as it goes); edit a copy and `mv` it over.

## Arm 2 (scar) pipeline: run_scar.sh

```
run_scar.sh -r ROOT -p PID [--lge REL | --lge-file FILE] [--from STEP] [--to STEP] [--keep]
run_scar_batch.sh -r ROOT -l LIST [-j 2]      # LIST: one "PID [LGE_REL]" per line
```

For a patient whose arm 1 is finished on the server (408-srv `pipeline_runs/anatomy_2026-12-07`).
`ROOT/config.yaml` needs `cardioscar_dir` (a local cardioscar env with `--deterministic`, branch
`deterministic` of the cardioscar fork) and `cardioscar.deterministic: true` (branch `deterministic` of
the cemrg-bivbuilder fork); the script stops otherwise.

| Step | What runs | Stops when |
|---|---|---|
| stage | copies the patient from the server (no heart mesh, no smooth images) and the LGE of the session plan (or `--lge`, relative to `complete/01_data_stanford`) | no LGE |
| flip | `check_lge_flip.py`: header rule (`flip_lge = flip_sax` when the LGE and cine SAX slices are parallel within 10 degrees and stacked the same way) + picture check (clear when the contrast gap >= 0.10 and the larger contrast >= 0.20). Goes on with the header rule when the picture agrees or is undecided | header rule does not apply, or a clear picture disagrees (check by eye) |
| segment | `bivbuilder-scar segment` (VentriScar) on the scanner LGE, `flip_lge` false; then `ring_check.py`: VentriScar LV ring radius / CardioForm's on the matching cine slices (Stanford: median 1.02, normal up to 1.17; 0331f 1.83, wrong seg) | no `_lge_seg`; ring ratio > `RING_MAX` (1.3): check by eye, then `RING_MAX=0 run_scar.sh ... --from segment` if it is fine |
| shift | `lge_offset.py shift` (PSIR safe), then `flip_lge` from the flip step | |
| align, mask, prepare, train, apply | `bivbuilder-scar ... --arm both`; mask always `--no-include-bloodpool` | any non-zero exit; train: run record not deterministic; after apply, `field_check.py`: the `lge` map is almost constant (p95-p5 on the LV < 0.2 of the training data: training diverged). A constant `seg` map with scar labels in the training data gives a warning only |
| unshift, zero | `lge_offset.py unshift`, `bivbuilder-scar zero` | |
| lvonly | `lvonly.py`: `scar/<PID>_myo_scar_lge_masked_lvonly.vtk` = the lge `_lvfield.vtk` with only elemTag 1 (LV) and 2 (RV); valve elements (tags 3-6) removed. Tag 2 is zero (see below). Same as ParaView Threshold on elemTag 1..2 (identical on AJR5d03319) | output missing |
| sync | `lge/`, `scar/`, `subject.yaml`, aligned mesh, logs back to the server (checksum check); local folder deleted unless `--keep` | copy differs |

Time per patient on the RTX A2000, deterministic (batch of 2026-12-11): `lge` model about 16 min, `seg` model
1-2.5 min (early stop), about 19 min in all; 2 in parallel about 18 min each. Since cardioscar `aef9c54`
(CUDA graphs, same weights bitwise) training is about 2x faster; `CARDIOSCAR_CUDA_GRAPHS=0` turns it off.
Why deterministic: plain GPU training of the same case with the same seed gave per-node correlation of only
about 0.93 between runs (`lge` result; CUDA `scatter_add` uses atomics); deterministic runs repeat at 0.994.
CPU and GPU runs still differ (about 0.88): the `lge` result is sensitive to small numerical changes.
Why no blood pool in the mask: with it, the blood can set the intensity maximum and compress the wall values
(032e1: maximum 281 with, 218 without).

### Using the scar maps (simulations)

- Use `scar/<PID>_myo_scar_lge_masked_lvonly.vtk` and select **elemTag 1 only**. Tag 2 (RV) is all zeros
  (no LGE data there); with tags 1 + 2 a healthy estimate seeds on the zeros and calls most of the LV scar.
- `scar_probability` is not a probability: it is the LGE intensity rescaled to 0..1 by each case's sampled
  minimum and maximum. A fixed cut (e.g. 0.5) means different things per case (PSIR cases: far too much scar).
  A per-case threshold (mean + k SD of healthy tissue) gives the same elements on `scar_probability` and `raw_lge`.
- ccdaf `tissue_property` (BZ > mean + 2 SD, core > mean + 3 SD): if the automatic healthy estimate keeps
  about 100% of tag 1 as healthy, it has absorbed the scar (Stanford 032c5, 03338, 0333e: core 0% where
  VentriScar finds 7-15% scar). Then enter the mean and SD of VentriScar's healthy myocardium (label 2) by hand;
  values in CASE_NOTES. Do not use those values everywhere: in normal cases they add 3-5 points of scar.

## Both arms on one machine (local mode): run_local_batch.sh

For data that must stay on one machine (e.g. a laptop): no server, no sync.

```
run_local_batch.sh -r ROOT -l LIST [--intake-only] [--serial] [--frame N]
```

- `ROOT`: work folder with `config.yaml` and `config/` (copy them from an existing root, then set this
  machine's tool paths with `bivbuilder config set -r ROOT segtools_dir|m3d_dir|meshtool_dir|cardioscar_dir ...`
  and check with `bivbuilder config validate -r ROOT`).
- `LIST`: tab-separated, one patient per line, `PID  SAX  2CH  4CH  [LGE]`; each entry is a `.nii.gz` file
  (3D, or a 4D cine, which `nii_frame.py` cuts to one frame, `--frame N`) or a **folder holding one DICOM series** (spaces in paths are fine, tabs are not; `#` = comment).
  Without LGE only arm 1 runs.
- DICOM entries are converted by `dicom_to_nii.py` (dcm2niix): cines are cut to one frame (`--frame N`,
  default 0 = earliest trigger time, normally end-diastole; the Stanford inputs are frame 0), the LGE must be
  3D. A folder with more than one series, Secondary Capture images, or several dcm2niix outputs stops that
  patient. `dicom_series.py PATIENT_DICOM_DIR` lists the series (folder, description, files, slice positions,
  frames, type) to fill in the list; it reads headers only, no pixels and no patient fields.
- Intake: every input is copied into ROOT (cine -> `<PID>/anatomy/CINE_image_*`, LGE ->
  `lge_src/<PID>_lge_scanner.nii.gz`) and compared byte by byte (DICOM: converted); `ROOT/intake.tsv` keeps
  the source paths and md5 sums (DICOM folder: md5 of its files' md5 list). After `intake done` the source files are no longer needed and can be deleted.
  `--intake-only` stops there.
- Then per patient: `run_anatomy.sh`, then `run_scar.sh --lge-file` in the background while arm 1 of the next
  patient runs (one arm 2 at a time; `--serial`: one arm at a time). An arm that already finished is skipped,
  so the same command resumes after a stop or a fix. A stopped patient does not stop the others.
- `ROOT/LOCAL_ONLY` (made by this script) marks the root as local: `run_scar.sh` then never copies from or to the
  server, also when a stopped case is resumed by hand. Do not delete it.
- Logs: `ROOT/batch_logs/<PID>_arm1.txt`, `_arm2.txt`; status table: `ROOT/local_status.txt`.

Laptop test (RTX 3070, 4 cores, 15 GB; 03295 + 032e1, both arms, 2026-12-14): 37 min in all
(03295 arm 1 14.9 min, arm 2 8.7 min; 032e1 arm 1 11.6 min, arm 2 10.8 min); largest process 3.2 GB.

DICOM route tested (2026-12-14) on Siemens MAGNETOM Sola exports of an atrial study (DICOMDIR/PACS layout and
3D Slicer `seriesNNNN` layout): LAX cines (1 slice, 22-25 frames), 3D LGE (1.3 mm), a 2D SAX LGE stack;
every sampled DICOM pixel at the same physical point in the NIfTI with the same value; frame 0 = earliest
trigger time. Not tested: a SAX cine stack (not in that data) and the arms on converted data.

## Single tools

| Script | When | What it does |
|---|---|---|
| `check_sax_flip.py ANATOMY_DIR [--min-gap 0.15] [--png out.png]` | before `segment` | Flips the SAX in memory and correlates both versions with the 2CH/4CH where they cross. Prints `flip_sax: true/false` (exit 0) when both views agree and the mean gap is at least `--min-gap`, else `CHECK BY EYE` (exit 2) plus an overlay picture. Stops with `INPUT ERROR` (exit 3) if a long axis is not one slice or is parallel to the SAX. Gaps seen (CH2/CH4, all `true`, all agree with Jose): 032d7 0.37/0.57, 032e1 0.50/0.30, 03295 0.32/0.25, 03339 0.45/0.29, 032a4 0.11/0.34, 03293 0.58/0.12. No `false` case tested yet. |
| `check_lv_labels.py -r ROOT -p PID [--dry-run] [--png out.png] [--bp LABEL]` | after `segment`, before `refine` | Finds which CardioForm label is the LV wall and which the blood pool, with two rules: **inside** (the pool is closer to the LV centre; votes if the distance ratio <= 0.9; 0.70-0.79 on 9 Stanford cases) and **surface** (the wall touches the background more; votes if the gap >= 20 points; weak when the wall has gaps). Decides when the inside rule votes and the surface rule agrees or abstains. Writes `<PID>/anatomy_labels.yaml` only when the result differs from the project default. Never overwrites an existing patient file (exit 4). `CHECK BY EYE` (exit 2) + picture when the rules disagree, the inside rule abstains, or a label is < 30 ml (broken segmentation). After a check by eye: `--bp LABEL`. |
| `close_chamber_gaps.py -r ROOT -p PID [--apply]` | after `check_lv_labels.py`, before `refine` | Per valve, measures the gap between ventricle blood pool and atrium/vessel (refine builds a valve only within valve_WT = 4 mm). Bridges gaps up to 10 mm (background / own wall -> ventricle blood; defaults --radius 12.5 --tol 4); reports missing structures and larger gaps. Dry run by default; `--apply` keeps the original as `_cardioform.nii.gz`. Tested on 032d7 raw CardioForm (mitral gap 5.3 mm): MV 694 voxels after refine (manual fix 595, Jose 899). |
| `fix_thin_walls.py IN.nrrd OUT.nrrd --spacing 0.25 --min-wall 1.5 [--fin 1.0]` | after `smooth`, before `mesh` | Enforces a minimum wall thickness around the blood pools, fills background slits, removes specks, turns blood-pool slivers thinner than `--min-pool` (default 1.0 mm; e.g. the RV wedge tip at the septal insertion, 032a4: 3 tunnels and 8 mesh pinches) into wall, fills blood-pool islands and background bubbles. Keeps the NRRD header. `--fin F`: removes wall/valve fins thinner than F mm that no blood pool holds (solid minus its opening with a ball of diameter F; pools count as solid). Such fins (rim of RV wall at the TV/PV ring) are thinner than the 0.8 mm mesh and give single pinch vertices. 03317 and 0332b: 0.011 and 0.020 ml removed, meshes clean at default settings (other mesh sizes fixed 03317 only). A fin is kept when removing it would change the topology of the wall (local Euler number in a box around it): in 032a7 one fin was a thin membrane closing a loop, and removing it opened a tunnel. |
| `shell_repair.py IN OUT [--shell 2.5] [--close 2.5] [--tunnels auto\|cut\|cap\|off] [--cap 15] [--sax SAX]` | after `refine`, before `smooth` | Topology repair at the source (1.28 mm): one piece per blood pool (fragments to wall); thin strands in a pool to pool; a wall of at least `--shell` mm wherever a pool touches the background; largest solid piece only; enclosed background to wall. Tunnels through the whole heart (base: MV/TV rings, LV outflow and RV wall form a loop once the atria are removed) are **cut**: the thinnest tissue next to the channel is removed, then the pools are re-shelled. Tested on 032a9/03317: wall change -2 to -6 %, valve rings up to -18 % (032a9); `cap` (fill the channel with wall) adds +4 to +16 % tissue where the image shows fat/atria. **auto** (default): **cap** instead when >= 50 % of the channel lies outside the SAX stack (no image there; the shape comes from CardioForm's prior, so cutting removes invented tissue for nothing; 032a7: 54 % outside, the cut removed 51 ml of wall, the cap adds 18 ml). With `--sax` it also prints the share of the heart outside the SAX stack and `WARNING base reconstructed` when >= 3 % (seen 0-7.5 %; threshold provisional); the pipeline puts it in the summary and the report. Tunnels inside the solid (e.g. a valve that is a ring) are not handled. |
| `session_survey.py SOURCE_ROOT [--lge-csv FILE] [--only PID ...] [--all] [--max-gap 10] [--csv]` | diagnostic, outside the pipeline | Chooses ONE session per patient for both the cine (anatomy) and the LGE (scar). Candidates: sessions with SAX, 2CH, 4CH; adequate cine: SAX spacing <= 10 mm. Among adequate sessions: the session of the current LGE choice (WINNER in the selection CSV), else the highest scar fraction, else the largest SAX coverage. LGE: the WINNER if in that session, else the highest scar fraction (the WINNER is not always the highest, e.g. 032f4, 03332). Table (`*` and first row = chosen) or `--csv` (one line per patient: session, files, LGE, flags). Flags: CHANGE cine, CHANGE LGE, MIXED, 4CH stack, SAX spacing > 10 mm. NIfTI headers only, standard library only: `ssh HOST python3 - ROOT --lge-csv F < session_survey.py`. |
| `smooth_aligned.py -r ROOT -p PID [--force]` | instead of `bivbuilder-anatomy smooth` | PROTOTYPE. Same smooth step, but the refined seg is resampled onto world-aligned axes, so segsmooth reads the true voxel size (segtools takes diag(space directions) as spacing; for oblique scans the smoothing grid and mesh were anisotropic). No repo change. |
| `thin_wall_seg.py SMOOTH.nrrd 0.36 1.0 1.5` | after `smooth` | Reports where a blood pool is within r mm of the outside or the other blood pool. |
| `solid_topology.py SMOOTH.nrrd 1.5` | after the fix | Voxel topology of the wall: expect 1 piece, 2 enclosed cavities, 0 tunnels. Exit 0 clean, 1 not. Assumes 0.25 mm voxels. |
| `field_check.py CASE_DIR` | after `apply` (run by `run_scar.sh`) | Finds CardioScar maps that collapsed to a constant (seen on 032e0, 2026-12-17). Exit 1 for the `lge` map, warning for `seg`. |
| `mesh_topo_check.py MESH.vtk [--tags ...] [--surfaces 3] [--save-defects f.vtk]` | after `mesh` / `model` | Tet-mesh check: expect 3 closed surfaces, genus 0, 0 volume and 0 surface pinch vertices (surfaces touching at one point), 0 non-manifold edges. Prints `RESULT: clean` (exit 0) or `NOT CLEAN` (exit 1). |
| `fix_pinch_tets.py MESH_BASE [--tags 2 103 201 202 203 204] [--max-tets 2] [--rounds 3]` | `mesh` step, when the check fails. Not needed with meshtools3d >= 2.1.0: bivbuilder sets `fix_pinches = 1`, and a mesh that still fails the check leaves `<id>_heart_mesh.TOPOLOGY_CHECK_FAILED.txt` in `heart_mesh/` | At each pinch vertex, every face-connected group of solid tets except the largest that has <= `--max-tets` tets gets the tag of its most common blood-pool face neighbour (the heart mesh holds the pools, tags 1/3); with no pool neighbour the tets are deleted. `model` extracts only the solid tags, so the piece is left out. Nodes are not renumbered (.pts/.vtx unchanged); .elem/.vtk (and .lon on delete) rewritten, originals kept as `*.prepinch`. Seen on 032a4: one LV_myo tet touching the RV wall at a vertex on the RV insertion line; it moved with every mesh size (0.75/0.85) and `--min-pool 2.0`, so it is a mesher artefact, not a thin wall. Larger pieces are left alone (they mean a real defect). |
| `wall_contacts.py HEART_MESH_BASENAME` | after `mesh` | On the heart mesh (native tags), finds vertices where a cavity touches the outside or the other cavity. |

Labels assumed: native refine scheme (1 LV_BP, 2 LV_myo, 3 RV_BP, 103 RV_myo, 201-204 valves).

## check_lge_flip.py
Decides `flip_lge`. Puts the cine-based LV contours (refined seg) on every LGE slice, as-is and slice-reversed, and gives a blood-vs-wall contrast score for each. Trust the picture more than the score. Also prints the header rule (`-> header rule flip_lge: True|False|none`). The rule assumes the cine and LGE went through the same DICOM-to-NIfTI conversion; it held for all 48 Stanford cases (7 had an undecided picture because cine and LGE did not match well). Check the first cases of a new cohort by eye.
`python check_lge_flip.py <ROOT>/<PID> out.png`

## lge_offset.py
Makes a PS (negative-valued) LGE safe for the cardioscar arm and restores `raw_lge` to scanner units. Run in the cemrg-bivbuilder env.
- `python lge_offset.py shift "<scanner LGE>" <ROOT>/<PID>` after `segment`, before `align` (writes `lge/<PID>_lge.nii.gz` + `_lge_offset.json`; a MAG with min 0 gets offset 1, removed exactly by unshift).
- `python lge_offset.py unshift <ROOT>/<PID>` after `apply`, before `zero` (lge result only).
