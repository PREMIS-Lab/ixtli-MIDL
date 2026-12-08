"""Competitor methods trained on the cohorts, folds and features of the package.

``zoommil``
    ZoomMIL (Thandiackal et al., 2022): every 5x tile is encoded, k cells are zoomed to 10x
    and k of their tiles to 20x, so a slide costs ``N5 + 4k + 4k`` encoder passes and reads
    ``4k`` tiles at 20x.
``hdmil``
    HDMIL (Dong et al., 2025): DMIN, a CLAM-MB with Chebyshev KAN classifiers trained to
    classify from a Gumbel-sigmoid selection of the 20x tiles, and LIPN, a MobileNetV4-tiny
    on the 1.25x view of every tile distilled from DMIN's selection, which at inference keeps
    about a fixed fraction of the tiles.
``lrmil``
    LRMIL's slide-level distillation (Shin and Jeong, 2026): an attention MIL on every 5x or
    10x tile, guided in training by a teacher on the 20x tiles.
``admil``
    ADMIL (Stothers et al., 2026): PriorNet, an EfficientNet-B0 on the image of every 20x
    tile distilled from the attention of a full-bag ABMIL, chooses the K tiles that are
    encoded, and an ABMIL trained on those K tiles classifies the slide.

Each module has a trainer with the command line of ``ixtli_experiments.train.mil`` and an evaluation
that writes the layout of ``ixtli_experiments.evaluate.degradation`` under the run's ``evaluation``
directory, with the method's own strategy names.
"""
