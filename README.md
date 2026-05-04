
# SVM Image Classification

This project trains an SVM classifier on color images and saves the model for later prediction.

## Dataset layout

```
dataset/
	classes.txt
	train/
		<class_name>/
	test/
		<class_name>/
```

The class names must match the folder names under `train/` and `test/`.

## Training

CPU:

```
python train.py train
```

Common options:

- `--image-size 64` (default 64)
- `--model models/svm.pkl`
- `--c 10.0`
- `--gamma scale`

## Prediction

CPU:

```
python train.py predict --image dataset/test/1/example.jpg
```

```
python train.py predict --image dataset/test/1/example.jpg
```






https://bhpan.buaa.edu.cn/link/AA09444BE95A2442329612B90712AACBA4