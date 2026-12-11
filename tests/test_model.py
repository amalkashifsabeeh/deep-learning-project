import torch

from inpaint.models import ARCHS, InpaintAE, inpaint_loss


def _batch(n=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 1, 28, 28, generator=g)
    mask = (torch.rand(n, 1, 28, 28, generator=g) < 0.4).float()
    return x, mask


def test_output_shape_and_range():
    for name, cls in ARCHS.items():
        x, m = _batch()
        out = cls(64).eval()(x, m)
        assert out.shape == x.shape, name
        assert 0.0 <= out.min() and out.max() <= 1.0, name  # sigmoid output


def test_model_cannot_see_the_hole_contents():
    """The most important check: if I change the pixels inside the hole, the output must not change."""
    for name, cls in ARCHS.items():
        net = cls(64).eval()
        x, m = _batch()
        x2 = x.clone()
        x2[m.bool()] = torch.rand(int(m.sum()))  # I put random values inside the hole only
        with torch.no_grad():
            assert torch.allclose(net(x, m), net(x2, m), atol=1e-6), f"{name} leaks the hole"


def test_inpaint_keeps_visible_pixels_exactly():
    for cls in ARCHS.values():
        x, m = _batch()
        out = cls(64).eval().inpaint(x, m)
        assert torch.equal(out[m == 0], x[m == 0])


def test_loss_is_zero_for_a_perfect_prediction_and_counts_only_the_hole():
    x, m = _batch()
    loss, hole = inpaint_loss(x.clone(), x, m)
    assert loss.item() == 0.0 and hole.item() == 0.0
    # an error on the visible pixels only must not show up in the hole term
    wrong = x.clone()
    wrong[m == 0] += 0.5
    _, hole = inpaint_loss(wrong, x, m)
    assert hole.item() == 0.0


def test_loss_survives_empty_and_full_masks():
    x = torch.rand(2, 1, 28, 28)
    for v in (0.0, 1.0):
        loss, _ = inpaint_loss(torch.rand_like(x), x, torch.full_like(x, v))
        assert torch.isfinite(loss)


def test_bottleneck_size_changes_parameter_count():
    n = lambda L: sum(p.numel() for p in InpaintAE(L).parameters())
    assert n(16) < n(64) < n(256)
    assert n(64) == 178_833  # the number I report in the write-up


def test_one_batch_can_be_memorised():
    """A small version of the overfit check in sanity.py: on one fixed batch the loss has to drop a lot."""
    torch.manual_seed(0)
    net = InpaintAE(64)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    x, m = _batch(16)
    first = None
    for _ in range(150):
        loss, hole = inpaint_loss(net(x, m), x, m)
        opt.zero_grad(); loss.backward(); opt.step()
        first = first if first is not None else hole.item()
    assert hole.item() < 0.4 * first
