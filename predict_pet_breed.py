"""Run inference with any exported Oxford-IIIT Pet model in this project.

Example:
    python predict_pet_breed.py ^
        --model-dir exported_models/mobilenetv2_transfer ^
        --input new_images/pet.jpg
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input as mobilenet_v2_preprocess_input,
)
from tensorflow.keras.applications.resnet50 import (
    preprocess_input as resnet50_preprocess_input,
)
from tensorflow.keras.preprocessing.image import img_to_array, load_img


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CAT_BREEDS = {
    "abyssinian",
    "bengal",
    "birman",
    "bombay",
    "british_shorthair",
    "egyptian_mau",
    "maine_coon",
    "persian",
    "ragdoll",
    "russian_blue",
    "siamese",
    "sphynx",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict Oxford-IIIT Pet breeds from one image or a folder."
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        type=Path,
        help="Directory containing best_model.keras, class_names.json and metadata.json.",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to one image or a directory of images.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional CSV output path.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of highest-probability breeds to report (default: 3).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Inference batch size for a directory (default: 32).",
    )
    return parser.parse_args()


def read_json(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def find_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {input_path.suffix}")
        return [input_path]

    if input_path.is_dir():
        images = sorted(
            path
            for path in input_path.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            raise ValueError(f"No supported images found in: {input_path}")
        return images

    raise FileNotFoundError(f"Input path not found: {input_path}")


def apply_preprocessing(batch: np.ndarray, preprocessing_name: str) -> np.ndarray:
    batch = batch.astype(np.float32, copy=False)

    if preprocessing_name == "rescale_1_over_255":
        return batch / 255.0
    if preprocessing_name == "mobilenet_v2_preprocess_input":
        return mobilenet_v2_preprocess_input(batch)
    if preprocessing_name == "resnet50_preprocess_input":
        return resnet50_preprocess_input(batch)

    raise ValueError(
        "Unsupported preprocessing in metadata.json: "
        f"{preprocessing_name!r}"
    )


def load_image_batch(image_paths: list[Path], input_size: tuple[int, int]) -> np.ndarray:
    arrays = []
    for image_path in image_paths:
        image = load_img(image_path, target_size=input_size, color_mode="rgb")
        arrays.append(img_to_array(image))
    return np.stack(arrays, axis=0)


def species_from_breed(breed: str) -> str:
    return "Cat" if breed.lower() in CAT_BREEDS else "Dog"


def make_prediction_rows(
    image_paths: list[Path],
    probabilities: np.ndarray,
    class_names: list[str],
    top_k: int,
) -> list[dict[str, str | float]]:
    rows = []
    for image_path, image_probabilities in zip(image_paths, probabilities):
        top_indices = np.argsort(image_probabilities)[::-1][:top_k]
        predicted_index = int(top_indices[0])
        predicted_breed = class_names[predicted_index]
        top_predictions = "; ".join(
            f"{class_names[int(index)]}:{float(image_probabilities[index]):.4f}"
            for index in top_indices
        )
        rows.append(
            {
                "filename": str(image_path),
                "predicted_breed": predicted_breed,
                "predicted_species": species_from_breed(predicted_breed),
                "confidence": float(image_probabilities[predicted_index]),
                "top_predictions": top_predictions,
            }
        )
    return rows


def write_csv(rows: list[dict[str, str | float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.top_k < 1:
        raise ValueError("--top-k must be at least 1.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")

    metadata_path = args.model_dir / "metadata.json"
    metadata = read_json(metadata_path)
    model_path = args.model_dir / metadata["model_file"]
    class_names_path = args.model_dir / metadata["class_names_file"]
    class_names = read_json(class_names_path)

    if len(class_names) != int(metadata["num_classes"]):
        raise ValueError("class_names.json does not match metadata.json.")

    input_size = tuple(int(value) for value in metadata["input_size"])
    image_paths = find_images(args.input)
    top_k = min(args.top_k, len(class_names))

    print(f"Loading model: {model_path}")
    model = tf.keras.models.load_model(model_path, compile=False)
    rows = []

    for start in range(0, len(image_paths), args.batch_size):
        batch_paths = image_paths[start : start + args.batch_size]
        batch = load_image_batch(batch_paths, input_size)
        batch = apply_preprocessing(batch, metadata["preprocessing"])
        probabilities = model.predict(batch, verbose=0)

        if probabilities.ndim != 2 or probabilities.shape[1] != len(class_names):
            raise ValueError(
                "Model output does not match the number of exported classes: "
                f"output={probabilities.shape}, classes={len(class_names)}"
            )

        rows.extend(
            make_prediction_rows(batch_paths, probabilities, class_names, top_k)
        )

    for row in rows:
        print(
            f"{row['filename']} -> {row['predicted_breed']} "
            f"({row['predicted_species']}), confidence={row['confidence']:.2%}"
        )
        print(f"  Top {top_k}: {row['top_predictions']}")

    if args.output is not None:
        write_csv(rows, args.output)
        print(f"Saved predictions: {args.output}")


if __name__ == "__main__":
    main()
