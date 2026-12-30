# Itay's 10% labels experiment

In this experiment only 10% of the training images keep their true label (1,195 of 11,959 images). The subset is stratified by class with `split_seed=2026`, so the same images are labeled in every run.

All runs use the small `1.7K`-parameter student, the filtered validation set of 1,709 images, teacher `teacher_seed=265017005`, and early stopping with `patience=30` (max 200 epochs).

## Methods

| Folder | What the student gets for the 90% unlabeled images |
|---|---|
| `baseline` | Nothing: trains only on the labeled 10% |
| `pseudo_hard` | The teacher's predicted class, as a hard label |
| `pseudo_soft` | The teacher's full probability vector |

All methods use a single CrossEntropy term, with no `alpha` and no temperature. Unlike standard KD, the teacher does not add information on top of an existing label; it fills in a label that is missing.

```text
pseudo_hard:  unlabeled image target = [0, 1, 0, 0, 0, 0, 0, 0]            (teacher's class)
pseudo_soft:  unlabeled image target = [0.002, 0.991, 0.004, 0.001, ...]  (teacher's probabilities)
labeled 10%:  in both modes          = [0, 0, 0, 1, 0, 0, 0, 0]            (true label)
```

## Summary by method

| Method | Mean best val balanced accuracy | Std | Runs |
|---|---:|---:|---:|
| `baseline` | 85.19% | 1.12% | 3 |
| `pseudo_hard` | 94.73% | 1.36% | 3 |
| `pseudo_soft` | 95.25% | 0.81% | 3 |

For reference, the student trained on all true labels reached a mean of 93.79%.

## All runs

| Method | Seed | Best val balanced accuracy | Peak epoch | Last epoch | Log |
|---|---:|---:|---:|---:|---|
| `baseline` | 11 | 86.34% | 199 | 200 | [20261230_065536_642688](baseline/20261230_065536_642688/seed_11/history.csv) |
| `baseline` | 22 | 85.12% | 199 | 200 | [20261230_065948_372956](baseline/20261230_065948_372956/seed_22/history.csv) |
| `baseline` | 33 | 84.10% | 197 | 200 | [20261230_070359_128996](baseline/20261230_070359_128996/seed_33/history.csv) |
| `pseudo_hard` | 11 | 93.61% | 77 | 107 | [20261230_070814_122881](pseudo_hard/20261230_070814_122881/seed_11/history.csv) |
| `pseudo_hard` | 22 | 96.24% | 186 | 200 | [20261230_072145_678987](pseudo_hard/20261230_072145_678987/seed_22/history.csv) |
| `pseudo_hard` | 33 | 94.33% | 139 | 169 | [20261230_074653_863203](pseudo_hard/20261230_074653_863203/seed_33/history.csv) |
| `pseudo_soft` | 11 | 94.67% | 144 | 174 | [20261230_103737_767773](pseudo_soft/20261230_103737_767773/seed_11/history.csv) |
| `pseudo_soft` | 22 | 96.18% | 186 | 200 | [20261230_105923_851598](pseudo_soft/20261230_105923_851598/seed_22/history.csv) |
| `pseudo_soft` | 33 | 94.90% | 195 | 200 | [20261230_112440_076606](pseudo_soft/20261230_112440_076606/seed_33/history.csv) |

## Caveats

- The teacher was trained on the full training set, including the 90% treated here as unlabeled. Its labels on those images are 99.99% correct, so the `pseudo_hard` and `pseudo_soft` results are optimistic.
- `baseline` runs see about 10x fewer training steps per epoch, and they hit the 200-epoch cap while validation accuracy was still rising.
- All numbers are validation balanced accuracy. The students have not been evaluated on the test set yet.
- Each run's `best.pt` checkpoint is stored in the project's shared Drive folder, under `Labels10_results`.
