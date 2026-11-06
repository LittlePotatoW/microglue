# Third-party code modifications

The repository init commit `14d6380` is the supplied Glue Factory baseline. All current `gluefactory/` files were compared against it by Git. Among files present in both versions, only `models/matchers/lightglue.py` differs; all other shared files are unchanged. The upstream project revision corresponding to this init snapshot is not identified by the repository, so this comparison cannot detect changes that predate the init commit. Original third-party copyright and license notices remain in their respective files.

## Modified baseline file

- `gluefactory/models/matchers/lightglue.py`: added feature-specific input dimensions and SIFT scale/orientation settings; replaced automatic checkpoint downloads with local-path errors; added checkpoint projection validation and empty-keypoint handling. The file carries a modification notice.

## Extractor files added after init

- `gluefactory/models/extractors/utils.py`: adapted LightGlue extractor utilities for the project.
- `gluefactory/models/extractors/sift.py`: adapted LightGlue SIFT for the project feature-extraction and preprocessing interface.
- `gluefactory/models/extractors/disk.py`: adapted DISK integration for local checkpoints and caller-managed resizing.
- `gluefactory/models/extractors/aliked.py`: adapted ALIKED for the project; the original BSD-3-Clause notice remains in the source.

These added files carry modification notices. The exact upstream revision of each added implementation is not recorded; file origins and high-level adaptations are documented above.

## Removed files

- `gluefactory/models/extractors/superpoint_open.py` and its dedicated configuration were removed.
- The subsequently added original SuperPoint implementation was removed from the current source tree and is now supplied separately by users. It has restrictive terms; see `README.md`.
