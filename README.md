# MicroGlue

A local feature matching and translation estimation model for materials microscopy image stitching.

## Abstract

Stitching materials microscopy images is often challenging because of repetitive textures, weak textures, and photometric differences. We develop MicroGlue to extract local features with SuperPoint, establish correspondences using a fine-tuned LightGlue matcher, and estimate the relative translation between adjacent images through displacement binning. The training pairs used to fine-tune LightGlue are cropped from COCO images and materials microscopy images, with general photometric degradation and microscopy-inspired augmentation.

On a challenging test set of 600 image pairs, MicroGlue achieves success rates of 70.33% and 70.50% at tolerances of 8 px and 13 px, respectively, improving over the original SuperPoint + LightGlue by 31.16 and 31.33 percentage points.

## Visualization

![Matching and stitching results](https://github.com/LittlePotatoW/microglue/releases/download/v.init/1.png)

## Requirements

Python 3.10, PyTorch, and Jupyter Notebook. Users must obtain the original SuperPoint implementation and weights separately and comply with their [upstream license](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE).

Obtain the [official LightGlue repository](https://github.com/cvg/LightGlue), check out commit `eb42fee2d71449efb0aa5c10549752b5d75384d8`, and install it in the current Python environment, or set the `MICROGLUE_LIGHTGLUE_DIR` environment variable to the repository path. Place the SuperPoint weights at `microglue/wight/superpoint.pth`. See the [weight instructions](microglue/wight/README.md) for other checkpoints.

## Usage

- [Generate datasets](experiments/data/generate_dataset.ipynb); [dataset ablation experiments](experiments/data/ablation/).
- [Train MicroGlue](experiments/train/train_microglue.ipynb).
- [Evaluate MicroGlue](experiments/eval/evaluate_superpoint_microglue.ipynb). Set the test dataset paths and evaluation parameters in [eval_config.yaml](experiments/eval/eval_config.yaml).

Set the dataset paths in the notebooks before running them. The MicroGlue weights and test set will be released upon publication of the paper.

## Citation

To be added.

## License and Acknowledgments

This project is licensed under the [GNU Affero General Public License v3.0](LICENSE) (AGPL-3.0-only).

This project is built on [Glue Factory](https://github.com/cvg/glue-factory) and [LightGlue](https://github.com/cvg/LightGlue). Third-party code and weights are subject to their respective licenses; see [NOTICE](NOTICE) and the [third-party license information](third_party_licenses/README.md).
