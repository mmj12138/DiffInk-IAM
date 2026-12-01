<h1 align="center">
  DiffInk: Glyph- and Style-Aware Latent Diffusion Transformer  
  for Text to Online Handwriting Generation
</h1>

## Updates
- [2026/6/19] DiffMath is now on [arXiv](https://arxiv.org/abs/2606.19939), focusing on structured content generation.
- [2026/3/21] Code and pretrained weights are released.
- [2026/1/29] DiffInk is accepted by ICLR 2026 🎉🎉🎉.
- [2025/10/1] The DiffInk paper can be found at [arXiv](https://www.arxiv.org/pdf/2509.23624).


## Overview of TOHG
<div align="justify">

Text-to-Online Handwriting Generation (TOHG) refers to the task of synthesizing realistic pen trajectories $(G_i)$ conditioned on textual content $(T)$ and style reference $(S_i)$.

</div>

<div align="center">
  <img src="/imgs/TOHG_overview.png" alt="Overview of TOHG" width="70%">
</div>

## DiffInk vs. Character–Layout Decoupled Approaches
<div align="justify">

(a) A two-stage pipeline combining handwritten font generation with layout post-processing; (b) **DiffInk (Ours)**, which takes text and a style reference to directly output complete text lines. Unlike the two-stage pipeline, DiffInk generates more natural character connections rather than mechanically stitching bounding boxes.

</div>

<div align="center">
  <img src="/imgs/methods_compare.png" alt="Overview of TOHG" width="70%">
</div>


## Usage

### Install

- Create environment:: `conda create -n diffink python=3.8 -y`
- Install dependencies: `conda activate diffink && pip install -r requirements.txt`

### Data and Pretrained Weights

Download the dataset and pretrained weights from [Google Drive](https://drive.google.com/drive/folders/1h_uLmn-55WmbSBGh1ES8-rftAbDs8riB?usp=drive_link) or [Baidu Cloud](https://pan.baidu.com/s/1NhEoO_hIDOn2dC4qN1oe1A?pwd=ddra).

### IAM preparation

The training data preparer needs two sets of inputs.

- IAM-OnDB's `lineStrokes-all.tar.gz` and form-to-writer metadata `forms.txt` (also distributed as `form.txt`).
- The four Character Queries ground-truth files in one directory. Use `trainset_segmented.json`, `testset_v_segmented.json`, `testset_t_segmented.json`, and `testset_f_segmented.json`. [Character Queries on GitHub](https://github.com/jungomi/character-queries)

```bash
python -m prepare.iam_training \
  --archive datas/iam_raw/lineStrokes-all.tar.gz \
  --annotations datas/iam_raw/character-queries-annotations \
  --forms datas/iam_raw/forms.txt \
  --output datas/iam_train_no_rdp \
  --no-rdp
```

Run the command from the repository root with a new output directory. The original Character Queries script joins the published character annotations to the stroke archive and writes one JSON per annotated line. DiffInk-IAM then attaches IAM writer IDs, cleans and normalizes the trajectories, and writes writer-disjoint `train.h5`, `val.h5`, and `test.h5`. It reads the HDF5 files back for validation and writes `text.json`, `writers.json`, `splits.json`, and `report.json`. The training splits are determined by writer ID with seed 42.

Omit `--no-rdp` for the RDP variant with default epsilon 0.05. To reproduce the scaled no-RDP train and validation files, use `--no-rdp --coordinate-multiplier 0.25 --write-splits train val` with a separate output directory.

To keep the intermediate JSON for inspection, run `python -m prepare.iam_raw` with the same three input flags and a new `--output` directory. Pass that directory to `python -m prepare.iam_training --input` to build HDF5 from the saved JSON. Manual annotation review is optional.

The commands above invoke the unmodified [Character Queries converter](prepare/third_party/character-queries/convert_gt.py) through [prepare/iam_raw.py](prepare/iam_raw.py). The converter and its required modules are included under the upstream [MIT license](prepare/third_party/character-queries/LICENSE.md) from revision `2c4ca3d59ea787cd612ba57852cc0d8233028a72`. The local `dataset/__init__.py` only marks the package so that the converter can import the vendored point types without importing the upstream training stack.

### Training

- Train the **InkVAE** model with: `bash scripts/train_vae_ddp.sh`

- Then, train the **InkDiT** model with: `bash scripts/train_dit_ddp.sh`

- Finally, fine-tune the model on real data with: `bash scripts/tune_dit_ddp.sh`

### Inference

Run inference with: `CUDA_VISIBLE_DEVICES=0 python val_dit.py`

<!-- ## Copyright

This repository is provided for non-commercial research purposes only; for commercial use, please contact Prof. Lianwen Jin (eelwjin@scut.edu.cn).

For any issues encountered during use, please open an issue or contact Wei Pan (eewpan@mail.scut.edu.cn). -->

## Acknowledgements
- [ConvNeXt-V2](https://arxiv.org/abs/2301.00808), [DiT](https://arxiv.org/abs/2212.09748), [F5-TTS](https://arxiv.org/abs/2410.06885), [WriteLikeU](https://onlinelibrary.wiley.com/doi/epdf/10.1111/cgf.142621), and [OLHWG](https://arxiv.org/abs/2410.02309) provide valuable inspiration for this work.

- [CASIA-OLHWDB](https://nlpr.ia.ac.cn/databases/handwriting/home.html) and [IAM-OnDB](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database) datasets are valuable resources for this work.

## Citation
If you find this work useful or use this code in your research, please consider citing the following paper.

```bibtex
@inproceedings{pan2026diffink,
  title={DiffInk: Glyph- and Style-Aware Latent Diffusion Transformer for Text to Online Handwriting Generation},
  author={Wei Pan and Huiguo He and Hiuyi Cheng and Yilin Shi and Lianwen Jin},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=XKOEQFKFdL}
}
```

## License

Our code is released under the MIT License. The pretrained weights, which are trained using part of the CASIA-OLHWDB dataset, follow the [original license](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html) of the dataset.
