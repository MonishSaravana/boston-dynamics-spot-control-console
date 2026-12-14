# Datasets and run output

The public datasets below are used only by the offline perception benchmarks in the milestone reports and by 3 optional tests that skip without them. The console, the thermal app and the normal test suite run without them. They are not in this repository, so download them again when you want to rerun those checks.

## Public datasets

| Dataset | Used for | Download | Archive | License |
| --- | --- | --- | --- | --- |
| TUM RGB-D `freiburg1_xyz` | M2 mapping and objects, M4.5 tracking benchmark, `SCOPE_REAL_DATASET` test | [tgz](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz) | 448 MB | [CC BY 4.0](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) |
| TUM RGB-D `freiburg3_sitting_static` | M4 human and pose checks, M4.5 perception audit and runtime benchmark, `SCOPE_HUMAN_EPISODE` test | [tgz](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_sitting_static.tgz) | 444 MB | [CC BY 4.0](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) |
| Innsbruck Pointing at Objects (IPO) | M4 labeled pointing benchmark, `SCOPE_IPO_DATASET` test | [zip](https://iis.uibk.ac.at/public/datasets/ibkpointingdataset/ibkpointingdataset.zip) | 100 MB | None stated on the [dataset page](https://iis.uibk.ac.at/datasets/ipo) |

TUM's license allows sharing with attribution, but each extracted sequence is about 460 MB of PNG frames, which is too big for a Git repository. IPO's page and readme give no license, so it is not redistributed here.

If you publish results from these datasets, cite them. TUM asks for Sturm et al., "A Benchmark for the Evaluation of RGB-D SLAM Systems", IROS 2012. IPO asks for Shukla, Erkent and Piater, "Probabilistic detection of pointing directions for human robot interaction", DICTA 2015.

### Download

The milestone reports use `runs/m4-public-pose/`, so download the datasets there. Git ignores `runs/`.

```sh
mkdir -p runs/m4-public-pose && cd runs/m4-public-pose
curl -fLO https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz
curl -fLO https://webshare.cvg.cit.tum.de/g/rgbd/dataset/freiburg3/rgbd_dataset_freiburg3_sitting_static.tgz
curl -fL https://iis.uibk.ac.at/public/datasets/ibkpointingdataset/ibkpointingdataset.zip -o ipo.zip
tar -xzf rgbd_dataset_freiburg1_xyz.tgz
tar -xzf rgbd_dataset_freiburg3_sitting_static.tgz
unzip -q ipo.zip -d ipo
rm rgbd_dataset_freiburg1_xyz.tgz rgbd_dataset_freiburg3_sitting_static.tgz ipo.zip
cd ../..
```

That leaves about 1 GB in three folders:

```text
runs/m4-public-pose/rgbd_dataset_freiburg1_xyz/
runs/m4-public-pose/rgbd_dataset_freiburg3_sitting_static/
runs/m4-public-pose/ipo/Innsbruck_Pointing_Dataset/
```

The human test uses a 12-frame episode cut from `sitting_static`. To build it, run the snippet under "To recreate the optional human-test episode" in the [M4 report](milestone-4.md). Then run the full suite with all three optional tests:

```sh
SCOPE_REAL_DATASET=runs/m4-public-pose/rgbd_dataset_freiburg1_xyz \
SCOPE_HUMAN_EPISODE=runs/m4-estimated-episode \
SCOPE_IPO_DATASET=runs/m4-public-pose/ipo/Innsbruck_Pointing_Dataset \
SCOPE_HAND_MODEL=models/gesture_recognizer.task \
QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover
```

## Gesture model bundles

Gesture mode needs both MediaPipe bundles in `models/`, and the IPO test needs `gesture_recognizer.task`. Git ignores `models/` too. The [Qt console notes](qt-console.md#optional-gesture-models) explain them. These are Google's direct download links, and their sizes match the copies used for the reports:

```sh
mkdir -p models
curl -fL https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/latest/gesture_recognizer.task -o models/gesture_recognizer.task
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task -o models/pose_landmarker_lite.task
```

## Run output

Every `scope`, `thermal`, demo and benchmark command writes a new timestamped folder under `runs/`. Browser and UI review captures go to `output/`. Both are local and ignored by Git, and they grow until you delete them. Nothing in the repository reads from them.

The milestone reports name some of these folders, such as `runs/m45-audit/` and `runs/m4-final-viewer/humans.rrd`. The numbers in the reports are what those runs measured. The folders were deleted on 2026-12-14 to free about 2 GB. To look at a recording again, rerun the command printed next to it in the report.
