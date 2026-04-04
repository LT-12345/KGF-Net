<div align="center">
<h1>A Spectral-Index-Aligned Approach for Automated Plantation Segmentation in High-Resolution Multispectral Satellite Imagery</h1>
<h3>KGF-Net: expert-guided multimodal plantation segmentation for cross-region remote sensing</h3>

<p>
Tao Liu, HuaJun Huang, Huaiqing Zhang, Lin Hui, Yaowen Hu, Zerui Liu, Guoxiong Zhou, Peng Wang
</p>

<p>
Engineering Applications of Artificial Intelligence — Full Length Article
</p>
</div>

## Overview

This repository contains the official implementation of **KGF-Net**, a spectral-index-aligned multimodal segmentation framework for automated plantation extraction from high-resolution multispectral satellite imagery.

Plantation segmentation in real-world remote sensing scenes is challenging because of:
- limited spectral representation in optical imagery,
- blurred and fragmented plantation boundaries,
- complex background interference,
- and strong spectral variability across regions and sensors.

To address these issues, we propose **KGF-Net**, a unified end-to-end framework that combines optical imagery with vegetation-index guidance and expert-informed optimization. The method is designed for fine-grained plantation mapping under cross-region and cross-sensor shifts.

---

## Main Contributions

1. **HRSegDataset**: We construct a high-resolution plantation segmentation dataset spanning four continents — North America, Asia, Europe, and Africa — with unified annotation protocols and strict quality control. The dataset is released on Hugging Face as **ArtificialForest-HRSegDataset** to support reproducible research and cross-regional evaluation.

   Dataset link: https://huggingface.co/datasets/jkhsdfja/ArtificialForest-HRSegDataset

2. **KGF-Net**: We develop an integrated multimodal framework with four co-designed components:
   - **SIAF**: spectral-index-aligned fusion for pixel-level integration of vegetation indices and optical imagery;
   - **SABE**: boundary enhancement through hybrid relational modeling;
   - **CDGC**: suppression of spectrally confusing backgrounds with multi-scale channel-spatial coupling;
   - **FReSCO**: adaptive optimization to improve robustness under regional variation.

3. **Extensive validation**: Experiments on four in-house datasets and the public FAIS benchmark show that KGF-Net achieves superior or competitive performance compared with state-of-the-art segmentation methods, especially under cross-region and cross-sensor distribution shifts.

---

## Repository Structure

```text
KGF-Net/
├── configs/                 # training and testing configuration
├── dataprepare/             # dataset preprocessing scripts
├── models/                  # model definition
├── engine.py                # training / validation / testing loops
├── loader.py                # dataset loader
├── train.py                 # training entry point
├── test.py                  # testing entry point
├── utils.py                 # utilities, loss, logger, metrics, scheduler, optimizer
└── requirements.txt         # Python dependencies
```

---

## Environment Setup

We recommend using Python 3.8 with CUDA-compatible PyTorch.

> **Release note**
> - The public dataset is available on Hugging Face.
> - The codebase is released for research and reproducibility.
> - Pretrained checkpoints are not bundled in this repository by default. Please train the model first or provide your own checkpoint path in `configs/config_setting.py` before running `test.py`.

### 1. Create environment

```bash
conda create -n kgfnet python=3.8 -y
conda activate kgfnet
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> If you use GPU training, please ensure that your installed `torch`, `torchvision`, and CUDA versions are compatible with your local environment.

---

## Dataset Preparation

### 1. Prepare the dataset

The public dataset for this work is available on Hugging Face:

**ArtificialForest-HRSegDataset**  
https://huggingface.co/datasets/jkhsdfja/ArtificialForest-HRSegDataset

Recommended workflow:
1. Download the dataset from Hugging Face.
2. Organize or preprocess the images, masks, and spectral-index files according to your experiment setting.
3. Store the generated NumPy files under the dataset directory used by `configs/config_setting.py`, e.g. `dataprepare/HRSegDataset/`.

The training and testing pipeline expects preprocessed NumPy files stored under the dataset directory configured in `configs/config_setting.py`.

The default configuration currently uses:

```text
dataprepare/HRSegDataset/
```

For public release or your own experiments, you should change the dataset path in `configs/config_setting.py` to the dataset folder you actually use.

### 2. Expected preprocessed files

The loader reads `.npy` files such as:

```text
data_train.npy
mask_train.npy
data_val.npy
mask_val.npy
data_test.npy
mask_test.npy
ndvi_evi_train.npy
ndvi_evi_val.npy
ndvi_evi_test.npy
```

Depending on the experimental setting, the code can also read:

```text
ndvi_only_*.npy
evi_only_*.npy
gndvi_only_*.npy
savi_only_*.npy
```

### 3. Preprocessing scripts

The `dataprepare/` directory contains preprocessing scripts for different datasets and custom data organization. In particular:

- `Prepare_your_dataset.py`: prepare a custom dataset for this framework;
- other scripts in `dataprepare/`: dataset-specific preparation utilities.

If you use your own plantation dataset, organize your raw data first, then adapt and run `Prepare_your_dataset.py` to generate the required `.npy` files.

---

## Configuration

The main runtime options are defined in `configs/config_setting.py`, including:
- dataset directory,
- testing checkpoint path,
- input image size,
- batch size,
- number of epochs,
- optimizer and scheduler settings.

### Important configuration items

- `data_path`: path to the preprocessed dataset;
- `test_weights`: checkpoint path used by `test.py`;
- `datasets`: dataset name tag used for experiment organization.

Before testing, please make sure `test_weights` points to a valid trained checkpoint.

---

## Training

Run training with:

```bash
python train.py
```

A typical workflow is:
1. preprocess the dataset into `.npy` files;
2. check `configs/config_setting.py` and confirm `data_path`;
3. choose the multimodal setting in `train.py` through `EXPERIMENT_MODE`;
4. start training and monitor logs under `results/`.

By default, the current training script supports different multimodal settings through `EXPERIMENT_MODE` in `train.py`, including:
- `ndvi_evi`
- `ndvi_only`
- `evi_only`
- `gndvi_only`
- `savi_only`
- `no_multimodal`

Training outputs are saved under:

```text
results/
```

including logs, checkpoints, and prediction outputs.

---

## Testing

Before testing:
1. open `configs/config_setting.py`;
2. set `test_weights` to your trained checkpoint path, for example `results/KGF_Net_HRSegDataset/checkpoints/best_ndvi_evi.pth`;
3. confirm `data_path` points to the correct preprocessed dataset;
4. if you have not trained a model yet, run `train.py` first or provide an external checkpoint.

Then run:

```bash
python test.py
```

Test outputs are also saved under `results/`.

---

## Notes

- This codebase is designed for plantation segmentation with multispectral and spectral-index guidance.
- The current release keeps the training and testing pipeline lightweight and easy to modify for custom datasets.
- Pretrained checkpoints are not included in the repository by default.
- If you plan to release the full benchmark setup, please also provide the final public dataset link, pretrained checkpoints, and exact preprocessing protocol.

---

## Citation

If you find this repository useful in your research, please cite our work.

```bibtex
@article{liu2026spectral,
  title={A spectral-index-aligned approach for automated plantation segmentation in high-resolution multispectral satellite imagery},
  author={Liu, Tao and Huang, HuaJun and Zhang, Huaiqing and Hui, Lin and Hu, Yaowen and Liu, Zerui and Zhou, Guoxiong and Wang, Peng},
  journal={Engineering Applications of Artificial Intelligence},
  note={under review}
}
```

---

## Contact

**Corresponding author:** Peng Wang  
**Email:** t20252936@csuft.edu.cn

---

## Acknowledgement

We thank the open-source research community for making foundational segmentation and multimodal remote sensing research publicly available.
