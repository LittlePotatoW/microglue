# Model weights

Place the downloaded checkpoints in this directory. Checkpoint files (`*.pth`) are ignored by Git; this file keeps the directory in the repository.

## Checkpoint sources

- `superpoint.pth`: [LightGlue SuperPoint v1 checkpoint](https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_v1.pth).
- `depth-save.pth`: [DISK depth-reward checkpoint](https://github.com/cvlab-epfl/disk/blob/master/depth-save.pth).
- `aliked-n16.pth`: [ALIKED n16 checkpoint](https://github.com/Shiaoming/ALIKED/blob/main/models/aliked-n16.pth).
- `superpoint_lightglue.pth`: [LightGlue SuperPoint matcher](https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/superpoint_lightglue.pth).
- `disk_lightglue.pth`: [LightGlue DISK matcher](https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/disk_lightglue.pth).
- `aliked_lightglue.pth`: [LightGlue ALIKED matcher](https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/aliked_lightglue.pth).
- `sift_lightglue.pth`: [LightGlue SIFT matcher](https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv/sift_lightglue.pth).
The LightGlue checkpoints are from the [official v0.1_arxiv release](https://github.com/cvg/LightGlue/releases/tag/v0.1_arxiv). The SIFT extractor is provided by OpenCV and has no separate checkpoint.

## License terms

The original SuperPoint checkpoint and inference implementation are subject to [separate restrictive terms](https://github.com/cvg/LightGlue#license); they are not redistributed here. The official LightGlue repository states its matcher code and pretrained matcher weights are Apache-2.0, with the SuperPoint exception applying to the extractor and its weights. ALIKED is BSD-3-Clause and DISK is Apache-2.0. See [third-party notices](../../third_party_licenses/README.md).
