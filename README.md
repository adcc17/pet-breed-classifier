# Pet Breed Classifier

Recognizes 37 cat and dog breeds from a photo. We compare five convolutional networks on the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/): three trained from scratch and two that start from ImageNet weights.

**Best result: 89.3 % test accuracy with MobileNetV2**, a model about 9 times smaller than ResNet50.

![Test accuracy of the five models](results/model_comparison.png)

## Results

All models use the same split and the official test set of 3,669 images. Precision, recall and F1 are averaged over the 37 breeds.

| Model | Training | Parameters | Accuracy | Precision | Recall | F1 | Run with outputs |
| :-- | :-- | --: | --: | --: | --: | --: | :-- |
| Simple CNN | from scratch | 0.12 M | 11.9 % | 0.141 | 0.120 | 0.106 | [Kaggle](https://www.kaggle.com/code/hieuluongthe/simple-cnn) |
| Compact DenseNet | from scratch | 1.75 M | 18.2 % | 0.242 | 0.182 | 0.162 | [Kaggle](https://www.kaggle.com/code/hieuluongthe/densenet-complex-cnn) |
| Residual CNN | from scratch | 11.34 M | 28.3 % | 0.340 | 0.284 | 0.267 | [Kaggle](https://www.kaggle.com/code/hieuluongthe/complex-cnn) |
| ResNet50 | transfer learning | 24.12 M | 89.0 % | 0.894 | 0.889 | 0.889 | [Kaggle](https://www.kaggle.com/code/hieuluongthe/resnet) |
| **MobileNetV2** | transfer learning | 2.60 M | **89.3 %** | 0.896 | 0.893 | 0.893 | [Kaggle](https://www.kaggle.com/code/hieuluongthe/transfer-learning) |

**What we learned**

1. **Pretraining matters far more than model size.** With about 80 training images per breed, the best network trained from scratch reaches 28 %. Starting from ImageNet weights gives about 89 %.
2. **A small model is enough.** MobileNetV2 and ResNet50 differ by 0.4 points in a single run each, too little to rank them on accuracy. MobileNetV2 wins on size.
3. **The hard part is similar breeds, not cats against dogs.** MobileNetV2 separates cats from dogs 99.4 % of the time. Its most common mistakes are between look-alikes:

| True breed | Predicted as | Share of that breed |
| :-- | :-- | --: |
| American Pit Bull Terrier | Staffordshire Bull Terrier | 25.0 % |
| Egyptian Mau | Bengal | 19.6 % |
| Ragdoll | Birman | 19.0 % |

## Method

- **Data:** 3,680 images for training and validation, split 80/20 with equal breed shares (2,944 / 736), and 3,669 test images from the official split.
- **Augmentation:** rotation, shift, zoom and horizontal flip, on training images only.
- **From scratch:** a 3-block CNN, a residual network and a compact DenseNet, all built layer by layer in Keras.
- **Transfer learning, in two steps:** train a new classifier on top of the frozen network (learning rate 0.001), then unfreeze the last layers and fine-tune gently (learning rate 0.00001).
- **Model selection:** the epoch with the lowest validation loss is saved and used for the test.

## Repository structure

```
├── notebooks/
│   ├── 01_simple_cnn.ipynb
│   ├── 02_residual_cnn.ipynb
│   ├── 03_compact_densenet.ipynb
│   ├── 04_mobilenetv2_transfer.ipynb
│   └── 05_resnet50_transfer.ipynb
├── results/                  comparison table and chart
├── predict_pet_breed.py      predict the breed of new photos
└── requirements.txt
```

## Run it

**1. Install**

```sh
pip install -r requirements.txt
```

**2. Get the data.** Download `images.tar.gz` and `annotations.tar.gz` from the [dataset page](https://www.robots.ox.ac.uk/~vgg/data/pets/) and extract both into `data/`, so that you have `data/images/` and `data/annotations/`. To keep the data elsewhere, set the environment variable `PET_DATA_DIR`.

**3. Train.** Open a notebook from the `notebooks` folder and run all cells. A GPU is strongly recommended. Each notebook saves its best model to `exported_models/<model>/`, together with the class names and the preprocessing it needs.

**4. Predict**

```sh
python predict_pet_breed.py --model-dir exported_models/mobilenetv2_transfer --input photo.jpg
```

`--input` also accepts a folder. Add `--output predictions.csv` to save the results.

## Limitations

- Each result comes from one training run. The from-scratch models vary noticeably between runs because their initial weights are not seeded; earlier runs of the residual CNN scored higher.
- The test set was looked at several times during development, so the scores may be slightly optimistic.
- The model always answers with one of the 37 breeds, even for a mixed breed or a photo without a pet.

## Team

Course project by a team of three, National Economics University (Hanoi), 2026.

Lương Thế Hiếu ([@adcc17](https://github.com/adcc17)), code · Bế Thành Tiến ([@Tienachilles](https://github.com/Tienachilles)) · Lê Huy Hoàng ([@helian16](https://github.com/helian16))

Dataset: O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar, "Cats and Dogs", CVPR 2012.
