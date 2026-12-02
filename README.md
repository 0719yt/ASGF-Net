# ASGF-Net

PyTorch implementation of **Adaptive Sparse and Gated Fusion Network for Multimodal Macular Disease Classification**. The network takes a paired color fundus photograph (CFP) and optical coherence tomography (OCT) B-scan. Separate ResNet18 encoders and Intramodal Feature Enhancement (IFE) produce spatial features. Bidirectional cross-attention uses a learned entmax sparsity parameter and a sample gate for each query direction.

## Installation

From the repository root, use Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
```

## Model and inference

```python
import torch
from asgf_net import ASGFNet

model = ASGFNet().eval()
cfp = torch.randn(1, 3, 224, 224)
oct_image = torch.randn(1, 3, 224, 224)

with torch.inference_mode():
    logits = model(cfp, oct_image)
    probabilities = logits.softmax(dim=1)

print(probabilities.shape)  # torch.Size([1, 4])
```

The example runs with randomly initialized weights. For image inference, convert both inputs to RGB, resize them to 224 × 224, scale pixel values to `[0, 1]`, and apply ImageNet normalization with mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`. Load a full-model checkpoint before predicting.

```python
checkpoint = torch.load(
    "runs/CORE_FULL/seed_242/split/best_trainloss_model.pth",
    map_location="cpu",
    weights_only=True,
)
model.load_state_dict(checkpoint)
```

Output class indices follow the order `0=Normal`, `1=dryAMD`, `2=PCV`, and `3=wetAMD`.

## Train and evaluate

Request the images from the dataset providers. The training script expects one row per paired CFP and OCT image. [MMC-AMD dataset access](https://github.com/li-xirong/mmc-amd#data)

For a custom patient-level split, prepare `train.csv` and `test.csv` with disjoint patients, eyes, and images. Image paths can be relative to `--data-root`. Each eye needs a consistent patient ID and class label across its pairs. The row below uses example values.

```csv
fundus_path,oct_path,label,eye_id,patient_id
ImageData/cfp/example.jpg,ImageData/oct/example.jpg,0,eye_001,patient_001
```

```bash
python train.py --data-root data/mmc-amd --train-csv splits/train.csv --test-csv splits/test.csv --check-only
python train.py --data-root data/mmc-amd --train-csv splits/train.csv --test-csv splits/test.csv
```

Training uses 224 × 224 inputs, batch size 8, and ImageNet initialization for both backbones by default. It uses AdamW and cross-entropy with label smoothing of 0.05. The backbone and head learning rates start at `1e-5` and `1e-4`, with weight decay `2e-4` and a 0.5 learning-rate multiplier at epochs 20 and 30. Training runs for up to 200 epochs. A five-epoch moving average of training loss determines early stopping and checkpoint selection. Evaluation follows checkpoint selection. Use `--no-pretrained` for random backbone initialization.

Each run saves the selected checkpoint, training history, image-pair predictions, confusion matrix, class metrics, and the six summary metrics in `paper_metrics.csv`. Obtain the retinal images and any trained ASGF-Net weights separately.

## Paper split and ablations

The paper evaluates a fixed patient-level split. The authors keep the original image-pair CSVs locally. The aggregate split sizes are shown below.

| Split | Image pairs | Patients |
| --- | ---: | ---: |
| Training | 975 | 484 |
| Test | 245 | 121 |

With a local copy of the original split, place `train.csv`, `test.csv`, and `split_lock_sha256.json` in `dataset_split/` and point `--data-root` to the MMC-AMD directory containing `ImageData`. The training script checks the two CSVs against the local SHA-256 manifest.

```bash
python train.py --data-root data/mmc-amd --split-dir dataset_split --check-only
python train.py --data-root data/mmc-amd --split-dir dataset_split
python train.py --list-models
```

The full model is `CORE_FULL` in run directories and `FULL_E5` in the original experiment records. Use `--models` to choose a configuration or a comma-separated list. `--models ALL` runs the eight core configurations, and `--models PAPER` also runs the detailed structural ablations. Runs use the paper seeds by default, with seed 123 for `CORE_GATE` and seed 242 for every other configuration.

| Configuration | IFE | Adaptive sparse attention | Sample gate |
| --- | --- | --- | --- |
| `CORE_BASE` | Off | Off | Off |
| `CORE_SMA` | On | Off | Off |
| `CORE_ALPHA` | Off | On | Off |
| `CORE_GATE` | Off | Off | On |
| `CORE_SMA_ALPHA` | On | On | Off |
| `CORE_SMA_GATE` | On | Off | On |
| `CORE_ALPHA_GATE` | Off | On | On |
| `CORE_FULL` | On | On | On |

Disabling IFE bypasses both its self-attention and feedforward layers. Disabling adaptive sparse attention uses Softmax. Disabling the sample gate sets its multiplier to 1.

### Detailed structural ablations

| Component | Configuration |
| --- | --- |
| Input modalities | `CFP_ONLY`, `OCT_ONLY` |
| Intramodal enhancement | `NO_SMA`, `NO_SMA_MHSA`, `NO_SMA_UFFN` |
| Cross-modal directions | `NO_CROSS`, `NO_OCT_TO_CFP`, `NO_CFP_TO_OCT` |
| Cross-modal update | `NO_GATE`, `NO_CROSS_FFN`, `NO_CROSS_RESIDUAL` |
| Attention normalization | `SOFTMAX`, `FIXED_SPARSEMAX`, `FIXED_ALPHA15` |

`NO_SMA`, `NO_GATE`, and `SOFTMAX` are the same configurations as `CORE_ALPHA_GATE`, `CORE_SMA_ALPHA`, and `CORE_SMA_GATE`, respectively. The modality ablations in this table retain IFE in their active encoder.

Pass `return_aux=True` to the model to retrieve the attention weights, predicted α values, and gate values for both directions.
