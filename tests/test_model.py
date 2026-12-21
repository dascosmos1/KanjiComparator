import pytest
import torch

from kanji_comparator.models.siamese_cnn import ContrastiveLoss, KanjiSiameseNetwork


@pytest.mark.parametrize('size', [64, 96])
def test_embeddings_are_unit_vectors(size):
    model = KanjiSiameseNetwork(size).eval()
    x1, x2 = torch.randn(3, 1, size, size), torch.randn(3, 1, size, size)
    with torch.no_grad():
        e1, e2 = model(x1, x2)
    assert e1.shape == e2.shape == (3, 128)
    assert torch.allclose(e1.norm(dim=1), torch.ones(3), atol=1e-5)


def test_contrastive_loss():
    loss = ContrastiveLoss(margin=2.0)
    a = torch.nn.functional.normalize(torch.randn(4, 128), dim=1)
    same = torch.ones(4)
    assert loss(a, a, same).item() == pytest.approx(0.0, abs=1e-6)        # identical positives
    assert loss(a, -a, torch.zeros(4)).item() == pytest.approx(0.0, abs=1e-4)  # negatives at the margin
    assert loss(a, a, torch.zeros(4)).item() == pytest.approx(4.0, abs=1e-4)   # identical negatives
