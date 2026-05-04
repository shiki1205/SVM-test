import argparse
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

try:
	import cupy as cp
	from cuml.preprocessing import StandardScaler as CuStandardScaler
	from cuml.svm import SVC as CuSVC

	GPU_AVAILABLE = True
except Exception:
	GPU_AVAILABLE = False

from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def read_classes(classes_path: Path) -> tuple[list[str], list[str]]:
	class_folders: list[str] = []
	class_labels: list[str] = []

	for raw_line in classes_path.read_text(encoding="utf-8").splitlines():
		line = raw_line.strip()
		if not line:
			continue
		parts = line.split(maxsplit=1)
		folder_name = parts[0]
		label_name = parts[1] if len(parts) > 1 else parts[0]
		class_folders.append(folder_name)
		class_labels.append(label_name)

	if not class_folders:
		raise ValueError(f"No classes found in {classes_path}")

	return class_folders, class_labels


def load_images_from_folder(
	folder: Path,
	label_index: int,
	image_size: int,
	show_progress: bool,
) -> tuple[list[np.ndarray], list[int]]:
	images: list[np.ndarray] = []
	labels: list[int] = []

	file_list = [p for p in folder.rglob("*") if p.is_file()]
	iterator = file_list
	if show_progress:
		iterator = tqdm(file_list, desc=f"Loading {folder}", unit="img")

	for file_path in iterator:
		if not file_path.is_file():
			continue
		try:
			with Image.open(file_path) as img:
				img = img.convert("RGB").resize((image_size, image_size))
				img_array = np.asarray(img, dtype=np.float32).reshape(-1)
				images.append(img_array)
				labels.append(label_index)
		except Exception:
			continue

	return images, labels


def build_dataset(
	dataset_dir: Path,
	class_folders: list[str],
	image_size: int,
	split: str,
	show_progress: bool,
) -> tuple[np.ndarray, np.ndarray]:
	split_dir = dataset_dir / split
	if not split_dir.exists():
		raise FileNotFoundError(f"Missing split folder: {split_dir}")

	all_images: list[np.ndarray] = []
	all_labels: list[int] = []

	for class_index, class_folder in enumerate(class_folders):
		class_dir = split_dir / class_folder
		if not class_dir.exists():
			raise FileNotFoundError(f"Missing class folder: {class_dir}")

		images, labels = load_images_from_folder(class_dir, class_index, image_size, show_progress)
		all_images.extend(images)
		all_labels.extend(labels)

	if not all_images:
		raise ValueError(f"No images found under {split_dir}")

	return np.stack(all_images, axis=0), np.array(all_labels, dtype=np.int64)


def train_model(
	dataset_dir: Path,
	classes_path: Path,
	model_path: Path,
	image_size: int,
	c_value: float,
	gamma_value: str,
	use_gpu: bool,
) -> None:
	class_folders, class_labels = read_classes(classes_path)
	
	x_train, y_train = build_dataset(dataset_dir, class_folders, image_size, "train", True)
	print(f"Loaded {len(x_train)} training samples from {dataset_dir / 'train'}")
	x_test, y_test = build_dataset(dataset_dir, class_folders, image_size, "test", True)
	print(f"Loaded {len(x_test)} test samples from {dataset_dir / 'test'}")

	if use_gpu:
		if not GPU_AVAILABLE:
			raise RuntimeError("CUDA SVM not available. Install CuPy + cuML under WSL2.")
		x_train_gpu = cp.asarray(x_train)
		x_test_gpu = cp.asarray(x_test)
		scaler = CuStandardScaler(with_mean=True, with_std=True)
		x_train_gpu = scaler.fit_transform(x_train_gpu)
		x_test_gpu = scaler.transform(x_test_gpu)
		print("Data normalized with CuML StandardScaler")
		model = CuSVC(kernel="rbf", C=c_value, gamma=gamma_value)
		print(f"Training CUDA SVM with C={c_value} and gamma={gamma_value}...")
		model.fit(x_train_gpu, y_train)
		print("Model training completed")
		y_pred = model.predict(x_test_gpu)
		y_pred_cpu = cp.asnumpy(y_pred)
	else:
		scaler = StandardScaler()
		x_train = scaler.fit_transform(x_train)
		x_test = scaler.transform(x_test)
		print("Data normalized with StandardScaler")
		model = SVC(kernel="rbf", C=c_value, gamma=gamma_value)
		print(f"Training SVM with C={c_value} and gamma={gamma_value}...")
		model.fit(x_train, y_train)
		print("Model training completed")
		y_pred_cpu = model.predict(x_test)
	print("Predictions on test set completed")
	acc = accuracy_score(y_test, y_pred_cpu)
	report = classification_report(y_test, y_pred_cpu, target_names=class_labels)

	payload = {
		"classes": class_labels,
		"class_folders": class_folders,
		"image_size": image_size,
		"use_gpu": use_gpu,
		"scaler": scaler,
		"model": model,
	}

	model_path.parent.mkdir(parents=True, exist_ok=True)
	with model_path.open("wb") as f:
		pickle.dump(payload, f)

	print(f"Accuracy: {acc:.4f}")
	print(report)
	print(f"Model saved to {model_path}")


def load_model(model_path: Path) -> dict:
	with model_path.open("rb") as f:
		payload = pickle.load(f)
	return payload


def preprocess_image(image_path: Path, image_size: int) -> np.ndarray:
	with Image.open(image_path) as img:
		img = img.convert("RGB").resize((image_size, image_size))
		return np.asarray(img, dtype=np.float32).reshape(1, -1)


def predict_image(model_path: Path, image_path: Path, use_gpu: bool) -> None:
	payload = load_model(model_path)
	classes = payload["classes"]
	image_size = payload["image_size"]
	scaler = payload["scaler"]
	model = payload["model"]

	x = preprocess_image(image_path, image_size)

	if use_gpu:
		if not GPU_AVAILABLE:
			raise RuntimeError("CUDA SVM not available. Install CuPy + cuML under WSL2.")
		x_gpu = cp.asarray(x)
		x_gpu = scaler.transform(x_gpu)
		pred = model.predict(x_gpu)
		pred = int(cp.asnumpy(pred)[0])
	else:
		x = scaler.transform(x)
		pred = int(model.predict(x)[0])

	print(f"Prediction: {classes[pred]}")


def main() -> None:
	parser = argparse.ArgumentParser(description="SVM image classification with model export")
	subparsers = parser.add_subparsers(dest="command", required=True)

	train_parser = subparsers.add_parser("train")
	train_parser.add_argument("--dataset", default="dataset", type=Path)
	train_parser.add_argument("--classes", default="dataset/classes.txt", type=Path)
	train_parser.add_argument("--model", default="models/svm.pkl", type=Path)
	train_parser.add_argument("--image-size", default=64, type=int)
	train_parser.add_argument("--c", default=10.0, type=float)
	train_parser.add_argument("--gamma", default="scale")
	train_parser.add_argument("--use-gpu", action="store_true")

	predict_parser = subparsers.add_parser("predict")
	predict_parser.add_argument("--model", default="models/svm.pkl", type=Path)
	predict_parser.add_argument("--image", required=True, type=Path)
	predict_parser.add_argument("--use-gpu", action="store_true")

	args = parser.parse_args()

	if args.command == "train":
		train_model(
			dataset_dir=args.dataset,
			classes_path=args.classes,
			model_path=args.model,
			image_size=args.image_size,
			c_value=args.c,
			gamma_value=args.gamma,
			use_gpu=args.use_gpu,
		)
	elif args.command == "predict":
		predict_image(
			model_path=args.model,
			image_path=args.image,
			use_gpu=args.use_gpu,
		)


if __name__ == "__main__":
	main()
