\# Brain Tumour Classification with Transfer Learning





\## 🧠 Project Overview



This repository implements a multi-model \*\*image classification pipeline\*\* for brain tumour detection from augmented MRI images. Seven state-of-the-art pretrained convolutional neural network architectures are benchmarked against each other using transfer learning, enabling a systematic comparison of their classification performance on the same dataset.



\---



\## 📁 Repository Architecture



```

.

├── dataset.py       # Data loading, splitting, augmentation

├── models.py        # Transfer learning model definitions

├── evaluate.py      # Metrics, classification reports, training plots

├── train.py         # Main training and orchestration script

└── requirements.txt

```



\### Script Descriptions



| Script | Description |

|---|---|

| `dataset.py` | Loads images from directory, performs train/val/test splitting, applies rescaling and data augmentation |

| `models.py` | Defines and compiles all seven transfer learning models with a shared classification head |

| `evaluate.py` | Generates per-class classification reports and comparative training history plots |

| `train.py` | Orchestrates the full pipeline: data loading → model initialisation → training loop → evaluation → plotting |



\---



\## 🏗️ Model Architectures



All models use \*\*ImageNet pretrained weights\*\* with frozen base layers, and share the same classification head:



```

Base Model (frozen)  →  GlobalAveragePooling2D  →  Dense(128, ReLU)  →  Dropout(0.5)  →  Dense(num\_classes, Softmax)

```



The following architectures are benchmarked:



| Model | Parameters | Notes |

|---|---|---|

| VGG16 | \~138M | Deep, sequential architecture |

| ResNet50 | \~25M | Residual connections |

| MobileNetV2 | \~3.4M | Lightweight, mobile-optimised |

| DenseNet121 | \~8M | Dense skip connections |

| InceptionV3 | \~23M | Multi-scale convolutions |

| EfficientNetB0 | \~5.3M | Compound scaling |

| Xception | \~22M | Depthwise separable convolutions |



\---



\## 🔄 Data Pipeline



\- Images are loaded from a directory using `tf.keras.preprocessing.image\_dataset\_from\_directory`

\- Resized to \*\*224 × 224\*\* pixels

\- Split into \*\*80% train / 10% validation / 10% test\*\*

\- Training set applies on-the-fly augmentation:

&#x20; - Rescaling (normalisation to \[0, 1])

&#x20; - Random horizontal and vertical flips

&#x20; - Random rotation (±20%)

\- All splits use `.cache()` and `.prefetch()` for GPU-efficient loading



\---



\## 🚀 Getting Started



\### 1. Clone the Repository



```bash

git clone https://github.com/your-username/brain-tumour-classification.git

cd brain-tumour-classification

```



\### 2. Install Dependencies



```bash

pip install -r requirements.txt

```



\### 3. Configure the Data Path



Open `dataset.py` and update `DATA\_DIR` to point to your dataset:



```python

DATA\_DIR = '/path/to/your/Augmented'

```



The dataset directory should follow this structure:



```

Augmented/

├── class\_1/

│   ├── image1.jpg

│   └── ...

├── class\_2/

│   └── ...

└── class\_n/

&#x20;   └── ...

```



\### 4. Train All Models



```bash

python train.py

```



This will sequentially train all seven models, print per-class classification reports, and display comparative training history plots.



\---



\## 📊 Outputs



After training, the pipeline produces:



\- \*\*Classification Report\*\* (per model) — precision, recall, F1-score per class

\- \*\*Training Accuracy Comparison\*\* — all models overlaid on a single plot

\- \*\*Validation Accuracy Comparison\*\*

\- \*\*Training Loss Comparison\*\*

\- \*\*Validation Loss Comparison\*\*



\---



\## ⚙️ Configuration



Key hyperparameters are defined at the top of their respective modules and can be adjusted before training:



| Parameter | Default | Location |

|---|---|---|

| `IMAGE\_SIZE` | `224` | `dataset.py` |

| `BATCH\_SIZE` | `32` | `dataset.py` |

| `EPOCHS` | `20` | `train.py` |

| `DATA\_DIR` | \*(set this)\* | `dataset.py` |



\---



\## 📄 License



This project is licensed under the \[MIT License](LICENSE).

