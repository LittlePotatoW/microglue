# Third-party software and model notices

Third-party components are subject to their own licenses, listed below. The project's root AGPL-3.0 license does not replace those terms. Retain original notices in source files and submodules.

## Original SuperPoint: separately obtained dependency

The active extractor is loaded from a user-supplied, pinned LightGlue installation. The local SuperPoint source file has been removed from the current source tree, but historical Git commits can still contain it. The default superpoint.pth is downloaded as superpoint_v1.pth from LightGlue. LightGlue states that the original SuperPoint inference file and weights are under a restrictive license, not Apache-2.0. Magic Leap limits use to noncommercial internal research and restricts redistribution, transfer and sublicensing.

- https://github.com/cvg/LightGlue#license
- https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE

The current source tree does not include the original SuperPoint implementation or its weights. Users must obtain and use them under the upstream terms. This notice does not grant additional rights. Any later distribution of original or derived artifacts requires a separate rights assessment.

## Components

| Component | Scope and license | Source |
| --- | --- | --- |
| Glue Factory | Bundled gluefactory/ core, Apache-2.0 subject to third-party exceptions. This repository contains adaptations; changes relative to the repository init commit 14d6380 and later added extractor files are documented in MODIFICATIONS.md. | https://github.com/cvg/glue-factory |
| LightGlue | Matcher implementation and referenced matcher checkpoints: Apache-2.0. Original SuperPoint is an exception. | https://github.com/cvg/LightGlue |
| ALIKED | Included extractor retains its BSD-3-Clause copyright and license. The n16 checkpoint is separately downloaded. | https://github.com/Shiaoming/ALIKED ; ALIKED-BSD-3-Clause.txt |
| Sacred | gluefactory/utils/stdout_capturing.py states that it is based on Sacred; MIT. | https://github.com/IDSIA/sacred ; SACRED-MIT.txt |
| DISK | Optional extractor uses Kornia and separately downloaded DISK checkpoint. DISK upstream states Apache-2.0; verify checkpoint and dependencies independently. | https://github.com/cvlab-epfl/disk |
| OpenCV | SIFT and ORB are provided by the installed OpenCV dependency. Consult the installed version license. | https://github.com/opencv/opencv/blob/4.x/LICENSE |

Checkpoint filenames and links appear in microglue/wight/README.md. Code license alone does not establish checkpoint terms. Separately installed packages, model checkpoints and datasets are not bundled in this source snapshot. Their applicable terms remain relevant to users and to any later redistribution. This inventory does not claim to list every transitive dependency. The repository does not grant rights to COCO or material images.

Sacred is listed because its file remains in the repository, even if the main paper pipeline does not call it. Keep the notices in individual files. See MODIFICATIONS.md for changes against the repository init baseline.
