"""Smooth top-k SVM loss of Berrada et al. (2018).

Vendored from https://github.com/oval-group/smooth-topk under the MIT license (LICENSE in
this directory); only the import paths are changed. The baseline CLAM uses
``SmoothTop1SVM`` as its instance loss on the subtyping cohorts.

References
----------
Berrada, L., Zisserman, A., Kumar, M. P. Smooth loss functions for deep top-k
classification. ICLR 2018.
"""
from .svm import MaxTop1SVM, MaxTopkSVM, SmoothTop1SVM, SmoothTopkSVM  # noqa: F401
