# vce-noise-identification

**A lightweight PyTorch Lightning framework for detecting and correcting mislabeled
frames in Video Capsule Endoscopy (VCE) datasets (demonstrated with the Galar dataset).**

vce-noise-identification trains a MobileNetV3-Small classifier to tell *normal* mucosa from
*anomaly* frames, and implements a full **noisy-label cleaning pipeline** based on
the EMBC2026 publication ([arXiv:2602.06938](https://arxiv.org/abs/2602.06938)). The pipeline
measures per-sample "noisiness" over several independent training runs, relabels
the frames most likely to be mislabeled, filters out the ones that cannot be
trusted, and then retrains on the cleaned data — improving the classifier's
macro-F1 without any manual re-annotation.

---

## Summary at a glance

| | |
|---|---|
| **Task** | Binary frame classification (`normal` vs. `anomaly`) on Galar VCE images |
| **Model** | `mobilenetv3_small_075` (timm), ImageNet-pretrained |
| **Method** | FCF noisy-label correction + filtering ([arXiv:2602.06938](https://arxiv.org/abs/2602.06938)) |
| **Storage** | All labels, splits and noise features live in a single DuckDB file (`galar.db`) |
| **Interfaces** | `vce-train` (train / measure), `vce-correct` (relabel), `vce-filter` (remove) |
| **Result** | ~0.72 macro-F1 on `raw_test`, matching the HANNAH reference within noise |

---

## Quickstart

```bash
# 1. Install (see docs/installation.md for prerequisites)
poetry install
source .venv/bin/activate

# 2. Train a baseline classifier on a cleaned table
vce-train --measure-mode metrics --table filtered --pretrained \
          --experiment-id my_first_run --devices 0

# 3. Inspect results
cat trained_models/my_first_run/mobilenet_v3_small/results.log
```

To run the **complete cleaning pipeline** (measure → correct → measure → filter →
retrain) end-to-end:

```bash
nohup ./run_full_pipeline.zsh >> nohup_full_$(date +%Y%m%d).out 2>&1 &
tail -f nohup_full_*.out
```

---

## Documentation

| Topic | File | What's in it |
|---|---|---|
| **Installation** | [docs/installation.md](docs/installation.md) | Prerequisites, Poetry setup, GPU/CUDA notes, troubleshooting |
| **Dataset & database** | [docs/dataset.md](docs/dataset.md) | `galar.db` layout, the tables each command reads/writes, image folder layout |
| **The cleaning pipeline** | [docs/pipeline.md](docs/pipeline.md) | The three/six-phase method, what each phase produces, the two driver scripts |
| **CLI reference** | [docs/cli-reference.md](docs/cli-reference.md) | Every flag of `vce-train`, `vce-correct`, `vce-filter` |
| **Architecture** | [docs/architecture.md](docs/architecture.md) | Source-file map, model, losses, noise-feature internals, output structure |


---

## How it works

A measurement model is trained on *all* frames several times with different seeds.
After every epoch it records, per frame, the loss, softmax confidence, prediction
entropy, whether the frame was just "learned" or "forgotten", and a GMM verdict on
the loss distribution. Aggregated across runs, the per-sample loss is scored by a
3-component Gaussian Mixture Model whose highest-mean component marks the likely-noisy
frames. The error-bound math then picks how many frames to **relabel**
(`k1`) and how many to **drop** (`k2`) so as to minimize a provable bound on the
post-cleaning label error. A second measurement round on the corrected labels drives
the residual-noise estimate down before the final filtering step. See
[docs/pipeline.md](docs/pipeline.md) for the full story and
[docs/architecture.md](docs/architecture.md#pipeline-data-flow) for a diagram of the
data flow.

---

## Reference

This framework builds directly on the following work:

- **noisy-label method** — Werner et al., "Reliable Mislabel Detection for Video Capsule Endoscopy Data" ([arXiv:2602.06938](https://arxiv.org/abs/2602.06938))

### Other work mentioned
- **Galar VCE dataset** — Le Floch et al., "Galar — a large multi-label video capsule endoscopy dataset", Scientific Data 12, 828 (2025) ([doi:10.1038/s41597-025-05112-7](https://doi.org/10.1038/s41597-025-05112-7))
- **Multi-task VCE classification** — Werner et al., "Seeing More with Less: Video Capsule Endoscopy with Multi-task Learning" (AMAI @ MICCAI 2025, Springer)
- **Ensemble VCE anomaly detection** — Werner et al., "Enhanced Anomaly Detection for Capsule Endoscopy Using Ensemble Learning Strategies" (EMBC 2025, IEEE)


## License & citation

If you use this framework, please cite the paper it implements:

```bibtex
@article{werner2026reliable,
  title={Reliable Mislabel Detection for Video Capsule Endoscopy Data},
  author={Werner, Julia and Oexle, Julius and Bause, Oliver and Floch, Maxime Le and Brinkmann, Franz and Tolle, Hannah and Hampe, Jochen and Bringmann, Oliver},
  journal={arXiv preprint arXiv:2602.06938},
  year={2026}
}
```





Related prior work on Galar/VCE that this project builds on:

```bibtex
@inproceedings{werner2025seeing,
  title={Seeing More with Less: Video Capsule Endoscopy with Multi-task Learning},
  author={Werner, Julia and Bause, Oliver and Oexle, Julius and Floch, Maxime Le and Brinkmann, Franz and Hampe, Jochen and Bringmann, Oliver},
  booktitle={International Workshop on Applications of Medical AI},
  pages={12--21},
  year={2025},
  organization={Springer}
}

@inproceedings{werner2025enhanced,
  title={Enhanced anomaly detection for capsule endoscopy using ensemble learning strategies},
  author={Werner, Julia and Gerum, Christoph and Nick, J{\"o}rg and Le Floch, Maxime and Brinkmann, Franz and Hampe, Jochen and Bringmann, Oliver},
  booktitle={2025 47th Annual International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC)},
  pages={1--7},
  year={2025},
  organization={IEEE}
}
```

```bibtex
@article{le2025galar,
  title={Galar-a large multi-label video capsule endoscopy dataset},
  author={Le Floch, Maxime and Wolf, Fabian and McIntyre, Lucian and Weinert, Christoph and Palm, Albrecht and Volk, Konrad and Herzog, Paul and Kirk, Sophie Helene and Steinh{\"a}user, Jonas L and Stopp, Catrein and others},
  journal={Scientific Data},
  volume={12},
  number={1},
  pages={828},
  year={2025},
  publisher={Nature Publishing Group UK London}
}
```


This project is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).

## Acknowledgments

This work was started within the **HANNAH** framework (University of Tübingen,
Embedded Systems group — https://github.com/ekut-es/hannah) before being extracted
and reworked into this standalone project (Apache-2.0); see [`NOTICE`](NOTICE).
