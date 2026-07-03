import logging
import os
import pathlib
from typing import Dict, List, Optional

import albumentations as A
import cv2
import duckdb
import numpy as np
from albumentations.pytorch import ToTensorV2

logger = logging.getLogger(__name__)

GALAR_DB = str(pathlib.Path(__file__).parent.parent / "galar.db")
GALAR_IMAGES = pathlib.Path(os.environ.get("GALAR_IMAGES", "/data/galar/images"))


def _connect(database_path: str):
    return duckdb.connect(database_path, read_only=True)


def _get_paths_noise(study_folder: pathlib.Path, table: str, database_path: str) -> List[pathlib.Path]:
    with _connect(database_path) as con:
        rows = con.sql(f"""
            SELECT video_num, frame_num
            FROM {table}
            ORDER BY {table}.filename ASC
        """).fetchall()
    return [
        study_folder / str(video_num) / f"frame_{frame_num:06d}.PNG"
        for video_num, frame_num in rows
    ]


def _get_paths_metrics(study_folder: pathlib.Path, table: str, database_path: str) -> List[pathlib.Path]:
    with _connect(database_path) as con:
        rows = con.sql(f"""
            SELECT file_path FROM {table} ORDER BY filename ASC
        """).fetchall()
    return [study_folder / row[0] for row in rows]


def _get_labels_noise(table: str, database_path: str) -> List[str]:
    with _connect(database_path) as con:
        if table == "metadata":
            rows = con.sql(f"""
                SELECT CASE pathologie WHEN 'none' THEN 'normal' ELSE 'anomaly' END AS label
                FROM {table}
                ORDER BY filename ASC
            """).fetchall()
        else:
            rows = con.sql(f"""
                SELECT noisy_label AS label FROM {table} ORDER BY filename ASC
            """).fetchall()
    return [row[0] for row in rows]


def _get_labels_metrics(table: str, database_path: str) -> List[str]:
    with _connect(database_path) as con:
        rows = con.sql(f"""
            SELECT label FROM {table} ORDER BY filename ASC
        """).fetchall()
    return [row[0] for row in rows]


def _get_filenames(table: str, database_path: str) -> List[str]:
    with _connect(database_path) as con:
        rows = con.sql(f"SELECT filename FROM {table} ORDER BY filename ASC").fetchall()
    return [row[0] for row in rows]


class GalarDataset:
    """Galar VCE dataset backed by DuckDB.

    Returns items as dicts: {"data": Tensor, "labels": int, "metadata": dict}.
    """

    CLASSES = ["normal", "anomaly"]

    def __init__(self, paths: List[pathlib.Path], labels: List[str],
                 transform: Optional[A.Compose] = None,
                 metadata: Optional[Dict] = None):
        assert len(paths) == len(labels)
        self.paths = paths
        self.labels = labels
        self.transform = transform or A.Compose([ToTensorV2()])
        self.metadata = metadata or {}
        self.label_to_idx = {name: i for i, name in enumerate(self.CLASSES)}

    # ------------------------------------------------------------------
    # Dataset protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict:
        image = cv2.imread(str(self.paths[index]))
        if image is None:
            raise FileNotFoundError(f"Image not found or unreadable: {self.paths[index]}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        data = self.transform(image=image)["image"]

        label_str = self.labels[index]
        target = self.label_to_idx[label_str]

        meta = {key: self.metadata[key][index] for key in self.metadata}
        return {"data": data, "labels": target, "metadata": meta}

    # ------------------------------------------------------------------
    # Class-level helpers expected by the module
    # ------------------------------------------------------------------

    @property
    def class_names(self) -> List[str]:
        return self.CLASSES

    @classmethod
    def splits(cls, database_path=None, data_folder=None,
               resolution=(224, 224), measure_mode="noise", table="metadata"):
        """Return (train_set, val_set, test_set)."""
        database_path = database_path or GALAR_DB
        study_folder = pathlib.Path(data_folder) if data_folder else GALAR_IMAGES
        resolution = list(resolution)

        # Train and eval use the same pipeline (resize only, no augmentation).
        transform = A.Compose([
            A.Resize(resolution[0], resolution[1]),
            ToTensorV2(),
        ])
        train_transform = eval_transform = transform

        mode = measure_mode

        if mode == "noise":
            paths = _get_paths_noise(study_folder, table, database_path)
            labels = _get_labels_noise(table, database_path)
            filenames = _get_filenames(table, database_path)
            metadata = {"filename": filenames}

            train_set = cls(paths, labels, transform=train_transform, metadata=metadata)
            # Dummy val/test sets: single sample, not used when limit_val_batches=0
            dummy = cls([paths[0]], [labels[0]], transform=eval_transform)
            return train_set, dummy, train_set

        elif mode == "metrics":
            train_paths = _get_paths_metrics(study_folder, table + "_train", database_path)
            train_labels = _get_labels_metrics(table + "_train", database_path)
            train_filenames = _get_filenames(table + "_train", database_path)

            test_paths = _get_paths_metrics(study_folder, "raw_test", database_path)
            test_labels = _get_labels_metrics("raw_test", database_path)
            test_filenames = _get_filenames("raw_test", database_path)

            train_set = cls(train_paths, train_labels, transform=train_transform,
                            metadata={"filename": train_filenames})
            test_set = cls(test_paths, test_labels, transform=eval_transform,
                           metadata={"filename": test_filenames})
            return train_set, test_set, test_set

        else:
            raise ValueError(f"Unknown measure_mode: {mode!r}")
