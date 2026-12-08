# Fine-Tuning ANN Workshop – Transfer Learning with VGG16

**Group members:**
- Nnamdi (9085175)
- Davisen (8899632)
- Carlos (9118309)
- Rangeetha (9081357)

**Course:** CSCN8010 – Foundations of Machine Learning Frameworks

## Subject

This workshop is about **Convolutional Neural Networks (CNNs)** and **transfer learning**.
Instead of training a CNN from zero, we take **VGG16**, a model already trained on 1.4 million ImageNet images,
and adapt it to a new task: classifying images of **cats vs dogs**.

The workshop compares two ways of using a pre-trained model:
- **Feature extraction:** all VGG16 layers are frozen, and only a new classifier on top is trained.
- **Fine-tuning:** the top VGG16 layers are unfrozen and trained again with a very small learning rate, so they adapt to the new task.

## Work summary

The challenge solution is at the bottom of `05D_fine_tuning_vgg16.ipynb`, in the section **"My Solution to the Challenge"**.
That section is self-contained, so it can be run without the class cells above it.

| # | Experiment | What is trained |
|---|---|---|
| 1 | Feature extraction baseline | Only the new classifier (VGG16 frozen) |
| 2 | Fine-tune last 4 layers | Classifier + VGG16 block 5, learning rate 1e-5 |
| 3 | Fine-tune last 8 layers (bonus) | Classifier + VGG16 blocks 4 and 5, learning rate 1e-5 |
| 4 | Baseline + data augmentation (bonus) | Same as 1, with random flip, rotation and zoom |
| 5 | ResNet50 feature extraction (bonus) | Only the new classifier (ResNet50 frozen) |

For each experiment, the notebook records the training and validation accuracy, plots the training curves,
measures overfitting (the gap between training and validation accuracy) and evaluates the best saved model on the test set.
It also answers the reflection questions.

### Results

Accuracy at the best epoch (lowest validation loss). **Gap** = training accuracy − validation accuracy; a bigger gap means more overfitting.

| Experiment | Trainable params | Train acc | Val acc | Gap | Test acc |
|---|---|---|---|---|---|
| 1. Baseline (frozen VGG16) | 3.3 M | 0.991 | 0.981 | 0.010 | 0.975 |
| 2. Fine-tune last 4 layers | 10.4 M | 0.998 | 0.979 | 0.019 | 0.974 |
| 3. Fine-tune last 8 layers | 16.3 M | 0.997 | 0.980 | 0.017 | 0.973 |
| 4. Baseline + augmentation | 3.3 M | 0.951 | 0.978 | −0.026 | 0.973 |
| 5. ResNet50 (frozen) | 0.5 M | 0.991 | 0.982 | 0.009 | **0.986** |

**Key findings:**
- The **frozen VGG16 baseline** was already very strong (97.5% test accuracy).
- **Fine-tuning did not improve accuracy** (97.4% and 97.3%). It lowered the validation loss but **increased overfitting**: the gap went from 1.0% to 1.7–1.9%.
- **Data augmentation removed the overfitting.** Training accuracy fell below validation accuracy, and accuracy stayed similar.
- **ResNet50** gave the best result (**98.6%**) with the fewest trainable parameters.
- **Main lesson:** when the pre-trained features already suit the task, feature extraction can be enough, and fine-tuning mostly adds overfitting.

## Dataset

The **Kaggle Dogs vs Cats (Asirra)** dataset: a subset of 5,000 images (2,000 train, 1,000 validation, 2,000 test, balanced between cats and dogs).
The images are not included in this repository, because the `data/` folder is in `.gitignore`.
To run the notebook, download the dataset from [Kaggle](https://www.kaggle.com/c/dogs-vs-cats) and place the subset here:

```
data/kaggle_dogs_vs_cats_small/
├── train/       (cat/, dog/)
├── validation/  (cat/, dog/)
└── test/        (cat/, dog/)
```

The subset uses images 0–999 of each class for training, 1000–1499 for validation and 1500–2499 for testing (see class notebook 05A).

## Repository contents

| File / folder | Description |
|---|---|
| `05D_fine_tuning_vgg16.ipynb` | Class notebook on VGG16 feature extraction and fine-tuning, with our challenge solution at the bottom |
| `ConvolutionalNeuralNetworks.ipynb` | Class notebook on CNN fundamentals (convolution, padding, strides, pooling) |
| `CourseNotebooks/` | Other course notebooks |
| `images/` | Images and animations used in the CNN notebook |
| `models/` | Saved MNIST model from the CNN notebook |
| `requirements.txt` | Python packages with exact pinned versions |
| `data/` | Dataset (not pushed to GitHub) |

The models trained in the challenge are saved to `saved_models/`. That folder is in `.gitignore` because the files are 60–110 MB each.

## How to run

1. Create and activate a virtual environment, then install the packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Make sure the dataset is available (see **Dataset** above).
3. Open `05D_fine_tuning_vgg16.ipynb` and run the cells in the **"My Solution to the Challenge"** section in order.

The VGG16 and ResNet50 ImageNet weights download automatically the first time they are used.
On a CPU, the whole challenge section took about 3–4 hours.

## References

- Chollet, F. *Deep Learning with Python*, 2nd edition, Chapter 8.
- [Keras transfer learning guide](https://keras.io/guides/transfer_learning/)
- [Keras VGG16 documentation](https://keras.io/api/applications/vgg/)
