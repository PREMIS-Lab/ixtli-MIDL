import torch


def test_smooth_top1_svm():
    from ixtli_experiments.vendored.smooth_topk import SmoothTop1SVM
    loss = SmoothTop1SVM(n_classes=2)(torch.randn(8, 2), torch.tensor([0, 1] * 4))
    assert torch.isfinite(loss)
