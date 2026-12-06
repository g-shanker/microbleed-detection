# FRST experiment workspace

A small, self-contained workspace for finding a better FRST (Fast Radial
Symmetry Transform) configuration. The detector takes the FRST map as an input
channel, so its quality matters a lot, and retraining the detector for every
idea is slow. This workspace instead scores how well the FRST map **alone**
separates annotated microbleeds from background clutter, which takes seconds
per variant.

Nothing in `src/` or `tests/` imports this directory. To remove it, see
[Removing the workspace](#removing-the-workspace).

## Layout

| File | Purpose |
|------|---------|
| `variants.py` | `FrstSpec` (every tunable setting) and `apply`, a configurable FRST. `FrstSpec()` is the original FRST, and `PIPELINE` the spec of the FRST the pipeline computes now. |
| `scoring.py` | Turns a FRST map into lesion scores and background peaks, and summarizes them into metrics. |
| `config.py` | Experiment settings and the expansion of sweeps into named variants. |
| `run.py` | Command-line runner. |
| `cache.py` | Saves every variant's scores per subject, so a stopped run resumes. |
| `maps.py` | Saves the FRST maps of chosen variants as pictures, to compare with the paper's figures. |
| `log.py` | Progress output, mirrored to `run.log`. |
| `config.example.toml` | Annotated example configuration. |
| `tests/` | Tests for the workspace (not part of the project's test gate). |

## Run an experiment

1. Preprocess a dataset with `microbleednet preprocess` (see the main README).
   Only subjects with a lesion mask are used, and only their unaugmented
   variant.
2. Copy the example configuration and edit `dataset_dir` and the sweep:

   ```shell
   cp experiments/frst/config.example.toml experiments/frst/config.toml
   ```

   On Windows PowerShell, use `Copy-Item` instead of `cp`.

3. List the variants without computing anything:

   ```shell
   uv run python -m experiments.frst.run --config experiments/frst/config.toml --dry-run
   ```

4. Run it from the repository root:

   ```shell
   uv run python -m experiments.frst.run --config experiments/frst/config.toml
   ```

`config.toml` and `results/` are git-ignored by `experiments/frst/.gitignore`.

Each variant costs roughly one FRST per subject: about 10 seconds for a
320 x 348 x 168 volume with the pipeline settings, more for `mode = "volume"`.
Start with `max_subjects = 10` to 20 and widen the sweep afterwards.

### Stopping and resuming

Every variant's scores on a subject are saved to `results/cache/<subject_id>/`
the moment they are computed. If the run is interrupted (Ctrl+C, a crash, a
closed terminal), run the same command again: finished scores are loaded
instead of recomputed, and only the missing ones are computed. This also means:

* **Adding variants** to the configuration later only computes the new ones.
* **Changing `recall_at` or `clutter_fractions`** needs no recomputation,
  because they are only applied when the scores are summarized.
* **Entries from before `outranked_by` and `peaks>P%` existed** are computed
  again, because they did not store the map maximum those columns need.
* **Changing `lesion_margin`, `exclusion_radius` or `peak_min_distance`**
  recomputes everything, since they change the scores. So does a change to
  a variant's settings, but only for that variant.
* **Reprocessed subjects** are noticed, because the cache entry is tied to the
  subject's files (path, size and modification time).

The cache does not notice edits to the code. **Delete `results/cache/` after
changing `variants.py` or `scoring.py`.** To keep two experiments apart, give
them different `output_dir` values (the cache and `results.csv` live there).

`results.csv` is still written once, at the end, but a rerun of a finished or
stopped experiment gets there quickly from the cache.

### Progress and logs

The run reports every step as it happens, and mirrors everything to
`results/run.log` (appended to on reruns, each run starting with a
`=== run started … ===` header). A trimmed example:

```text
[18:37:31] dataset: /data/preprocessed
[18:37:31] variants: 22; subjects: 20
[18:37:31] cache: 0 of 440 scores already computed; 20 of 20 subjects need work
[18:37:31] [1/20] subject-001
[18:37:32]   loaded in 0.4s: shape (190, 220, 60), spacing (0.5, 0.5, 2.0)
[18:37:34]   [1/22] pipeline: 3 lesions, 143 background peaks (peaks>5% 9, peaks>10% 3), 1.9s
[18:37:36]   [2/22] radii=[2, 3, 4]: 3 lesions, 151 background peaks (peaks>5% 11, peaks>10% 4), 1.5s
[18:38:40]   subject done in 69s; about 21m left
```

* Each variant reports how long it took and how many lesions and background
  peaks it scored on that subject. A variant with no peaks or no lesions
  stands out at once.
* On a rerun, the `cache:` line says how much is already done. A subject whose
  variants are all cached is skipped with one line (`all 22 variants cached`).
  A subject that is only partly cached marks the loaded variants as `cached`
  next to the seconds they originally took.
* After each subject that had to be computed, the log estimates the time left
  from the average of those subjects.
* The final table and the path of the outputs are logged too.
* If the run fails or is interrupted, that is written to `run.log` (with the
  traceback for a failure) before the error is raised, so it survives a closed
  terminal.
* `--dry-run` writes no log.

## What can be varied

Every field of `FrstSpec` in [`variants.py`](variants.py) can appear under
`[base]`, `[sweep]` or `[[variants]]`. The defaults are the **original** FRST,
the one the pipeline computed before the winner of the first rounds was ported:
the paper's four radii, slice-wise voting, per-slice normalization and no blur.
Fields you leave out keep these defaults, not the pipeline's current settings.

| Field | Meaning |
|-------|---------|
| `mode` | `slice` votes independently per axial slice (the original and the pipeline). `volume` votes in 3D using the voxel spacing from the image header. |
| `radii` | Voting radii in in-plane voxels. The per-radius maps are averaged. |
| `pre_blur_sigma` | Gaussian blur, in in-plane voxels, applied to the volume before the gradients are taken, to suppress noise. `slice` mode blurs each slice on its own, `volume` mode blurs in 3D over the same physical size. A blur also spreads the brain boundary inward by about three sigma, so combine larger values with `edge_margin`. |
| `alpha` | Exponent applied to the orientation projection map. |
| `blur_factor` | Gaussian sigma of each radius map, as a fraction of its radius. |
| `gradient_quantile` | Fraction of the weakest nonzero gradients (volume-wide, inside the brain) that do not vote. |
| `edge_margin` | In-plane voxels next to the brain boundary whose gradients do not vote. |
| `normalization` | Scale voting maps per slice (the original) or once per volume (the pipeline). |
| `through_slice_blur_mm` | Gaussian blur across slices, in mm, applied to the final map. |

The configuration offers three ways to build variants. Two reference variants
are always evaluated first:

* `pipeline`: the FRST the pipeline computes now. It is built from the pipeline's
  `FRST_*` constants, so it follows them. Currently that is `radii = [2, 3]`,
  `pre_blur_sigma = 1.0`, `edge_margin = 2`, `normalization = "volume"` and
  `through_slice_blur_mm = 1.0`.
* `original`: the FRST the pipeline computed before that. Results from the
  first rounds of this experiment called it `pipeline`.

A variant with the same settings as an earlier one is not computed again, so a
hand-written variant that equals `pipeline` shows up in `results.csv` as
`pipeline`. You can still pass its own name to `maps`.

* `[sweep]` with `sweep_mode = "one_at_a_time"` (default) changes one field at
  a time from `[base]`. This shows which settings matter at all.
* `sweep_mode = "grid"` tries every combination of the swept values. The count
  multiplies quickly.
* `[[variants]]` lists hand-written combinations. Use it for the promising
  combinations you found with a one-at-a-time sweep.

`[base]` holds overrides that every swept variant starts from. Set it to the
best settings so far to keep refining. Variants identical to an earlier one are
dropped.

## How variants are scored

For each subject, the FRST map yields:

* one **lesion score** per annotated lesion (26-connected component of the
  mask): the maximum FRST value inside the lesion widened by `lesion_margin`
  voxels, which absorbs small annotation offsets, and
* the **background peaks**: local maxima of the FRST map inside the brain, more
  than `exclusion_radius` voxels from every lesion and at least
  `peak_min_distance` voxels apart.

Scores are compared only within a subject, so they do not depend on the
absolute scale of a variant's FRST values. Results pool the lesions of all
subjects:

* `mean_auc`: for each lesion, the share of its subject's background peaks that
  score lower (ties count half), averaged over lesions. 1.0 means every lesion
  outranks all clutter; 0.5 is chance.
* `recall@K`: share of lesions that fewer than K background peaks of their
  subject match or exceed. This approximates sensitivity when each subject can
  afford about K false candidates.

Four more kinds of column describe the maps in terms of what a person sees when
they are shown on a linear grey scale up to their maximum, as in Figure 2 of the
paper. They exist because the raw number of background peaks is misleading: the
map is smooth and positive almost everywhere, so every faint ripple is a local
maximum, and most of the thousands of peaks per subject are far below the
lesions. On such a picture only responses that are a sizeable share of the
subject's maximum are visible.

* `outranked_by`: the median, over lesions, of how many background peaks of the
  lesion's subject match or exceed its score. Lower is better, and 0 means the
  lesion is the strongest thing in its subject.
* `lesion_vs_max`: the median, over lesions, of the lesion's score as a share of
  its subject's map maximum (inside the brain). Higher is better. It is how
  bright a typical lesion is in the picture, so a lesion at 0.05 is close to
  invisible however it ranks. It differs from the ranking metrics, because a
  variant can rank lesions well while a few strong responses elsewhere keep
  them dim.
* `lesions<5%`, `lesions<10%`: the share of lesions below that share of their
  subject's maximum. Lower is better.
* `peaks>5%`, `peaks>10%`: the mean number of background peaks per subject that
  reach that share of the subject's map maximum, so they show how many dots
  stand out next to the strongest response.

The shares come from `clutter_fractions`. All of these are computed when the
scores are summarized, so changing the setting needs no recomputation.

Variants are ranked by `mean_auc`, then by each `recall@K`. The clutter columns
do not affect the ranking. `results.csv` holds
the ranking together with every variant's settings, the lesion and subject
counts, and the seconds spent computing the variant. `variants.json` holds the
exact settings.

## Looking at the maps

Numbers cannot show whether a map looks like the paper's. `maps` computes
chosen variants on one subject and saves a picture with a row per variant: the
input slice, the FRST map, and the map with the annotated lesions ringed in red.
Every map is drawn on a linear grey scale up to its own maximum inside the
brain, like the maps in Figure 2 of the paper, so faint clutter is dark grey and
the strongest responses are white:

```shell
uv run python -m experiments.frst.maps --config experiments/frst/config.toml \
    --variants pipeline "pre_blur_sigma=1.0,mode=slice"
```

* `--variants` takes names as listed by `--dry-run` and in `results.csv`. Quote
  names that contain spaces, such as `"radii=[2, 3]"`.
* `--subject` picks the subject (the first one with a lesion mask by default)
  and `--slice` the axial slice (the one with the most lesion voxels by
  default). A subject with many lesions makes the better comparison.
* `--clip-percentile 99.9` shows the 99.9th percentile as white instead of the
  maximum, which brightens the weaker responses.
* `--nifti` also saves the volume, the lesions and each map as `.nii.gz` files,
  to open in a viewer. They are large (one float volume per variant).
* The pictures land in `results/maps/<subject_id>/comparison_z<slice>.png`.
  They are drawn with Pillow, which comes with `torchvision`, so nothing extra
  needs installing.

The command also prints, per variant, the map maximum, the number of background
peaks (and how many reach each share of the maximum), and how strong each
lesion's response is relative to that maximum. Lesions that reach only a few
percent of the maximum are invisible on the picture, however they rank.

A second line per variant says where the maximum sits: its voxel position and
slice, its distance in voxels from the brain edge and from the nearest lesion,
and the 99.9th percentile of the brain's values as a share of the maximum. The
maximum sets the scale of every picture, so this tells you what stretches it.
A maximum at the brain edge or in the first or last slices points to an edge
artefact, one far from every lesion on a vessel or another structure, and one
inside or next to a lesion to a real microbleed. A 99.9th percentile of only a
few percent of the maximum means a handful of outliers stretch the scale. Draw
the slice with the maximum by passing its number as `--slice`.

## Suggested next runs

After a sweep, these steps show whether the clutter is real or only how it is
counted. The variant names below come from a pre-blur sweep (see
`config.example.toml`); use the names from your own `results.csv`, and replace
`experiments/frst/results` with your `output_dir` if you changed it.

1. Run the experiment again. Entries cached before the clutter columns existed
   are computed again, so the first run takes as long as a fresh one. Use
   `python -u` so every log line appears immediately even when the output is
   redirected:

   ```shell
   uv run python -u -m experiments.frst.run --config experiments/frst/config.toml
   ```

2. Read the final table. It is at the end of `run.log`:

   ```shell
   sed -n '/^variant/,$p' experiments/frst/results/run.log
   ```

   Look at `outranked_by` and `peaks>10%` next to `recall@5` and `recall@20`. A
   variant whose clutter really shrinks has a lower `outranked_by` and fewer
   `peaks>10%` at the same or better recall.

3. Pick a subject with many lesions, which makes the better picture. The log
   lists every subject followed by the lesion count of its first variant:

   ```shell
   grep -E '\] \[[0-9]+/[0-9]+\] [^ ]+$|\[1/[0-9]+\] pipeline:' \
       experiments/frst/results/run.log
   ```

4. Save the maps of the reference and the best variants for that subject. Add
   the winners from step 2 and quote names that contain spaces:

   ```shell
   uv run python -m experiments.frst.maps \
       --config experiments/frst/config.toml \
       --subject mIP_Data_swan_UWD_100_T0 \
       --variants pipeline base "pre_blur_sigma=1.0,mode=slice" \
                  "pre_blur_sigma=1.0,mode=volume" --clip-percentile 99.9
   ```

   Run it a second time with `--clip-percentile 99.9` to see the weaker
   responses as well. Copy the pictures from
   `experiments/frst/results/maps/<subject_id>/` to the machine you view them on
   (for example with `scp`).

5. Compare each picture with Figure 2 of the paper. Draw them without
   `--clip-percentile` for this, because that is the paper's scale: with 99.9,
   white is a value only a few percent of the maximum, so lesions and speckle
   both saturate and look alike.
   * **A black background with a few white dots:** the clutter is mostly a
     matter of how the map is shown. The map already behaves like the paper's,
     and nothing needs reducing.
   * **Grey texture and many bright dots next to the lesion rings:** the maps
     are noisier than the paper's. Prefer the variant with the cleanest
     picture and the lowest `peaks>10%`, and check its lesion strengths in the
     printed numbers.
   * **Lesion rings on a dark spot:** that lesion is weak in the map, whatever
     the ranking says. Step 6 finds out why.

6. Find what is stronger than the lesions in the subjects where they are weak,
   which `lesion_vs_max` and `lesions<5%` in the table point out. Run `maps` for
   one such subject and one variant, and read the line that says where the
   maximum sits:

   ```shell
   uv run python -m experiments.frst.maps \
       --config experiments/frst/config.toml \
       --subject <weak_subject_id> --variants <best_variant>
   ```

   Then draw the slice that holds the maximum with `--slice <its number>` and
   open the NIfTI files (`--nifti`) in a viewer. The usual causes are a vessel,
   the brain edge or an unannotated microbleed, and each one needs a different
   fix: better vessel inpainting, a wider `edge_margin`, or a correction of the
   annotations.

7. Train the detector on the best two or three variants before adopting one,
   since the score only approximates detector quality.

## Limitations

* The score is a proxy for detector quality. It ignores how the network uses
  the FRST channel, so confirm the best few variants by training and
  evaluating the detector.
* Only the unaugmented variant of each subject is scored, using the saved,
  already-inpainted volume.
* With few lesions the metrics are noisy. Compare variants on the same subjects
  (the same `seed` and `max_subjects`) and treat small differences as ties.
* `mode = "volume"` assumes in-plane spacing is the smaller of the first two
  voxel sizes and takes the slice spacing from the header.

## Adopting a variant

The winner of the first rounds is already ported: the FRST in
[`src/microbleednet/core/transforms/frst.py`](../../src/microbleednet/core/transforms/frst.py)
uses the settings of the `pipeline` variant, which come from the `FRST_*`
constants in `src/microbleednet/constants.py`. `test_pipeline_spec_reproduces_the_pipeline_frst`
checks that this workspace and the pipeline compute the same map for them.

To adopt another variant, port its settings there and update the FRST tests. If
it uses a setting the pipeline does not have yet, such as `mode = "volume"`,
`gradient_quantile` or a different `normalization`, the pipeline function needs
that feature first. Then re-run `preprocess` (FRST maps are stored on disk) and
retrain the models. A dataset preprocessed with a different FRST will not match
a model trained with another one. The score is a proxy, so compare the old and
the new FRST by training the detector on the same split before relying on it.

Two things follow from the pipeline computing the FRST the same way as the
`pipeline` variant:

* Augmented variants get a brain mask that is translated with their volume, so
  that the edge margin applies where their brain really is.
* The inpainting workspace scores its FRST metrics with the pipeline's FRST, so
  its numbers changed with the port and cannot be compared with older ones.

## Run the workspace tests

The project's default test run only covers `tests/`. Run these explicitly and
skip the coverage gate, which applies to `src/`:

```shell
uv run pytest experiments/frst/tests --no-cov
```

## Removing the workspace

Delete the `experiments/` directory. Nothing else references it, and it adds no
dependencies, configuration or files outside that directory.
