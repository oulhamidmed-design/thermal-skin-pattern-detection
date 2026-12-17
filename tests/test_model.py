import numpy as np
import torch

from thermal.gradcam import grad_cam
from thermal.model import ThermalCNN, count_parameters
from thermal.preprocessing import preprocess
from thermal.synth import make_thermogram


def test_forward_shape_and_size():
    model = ThermalCNN(n_classes=4)
    assert model(torch.zeros(2, 3, 128, 128)).shape == (2, 4)
    assert count_parameters(model) < 500_000


def test_gradcam_returns_a_normalised_heatmap():
    temp, _ = make_thermogram("hotspot", np.random.default_rng(0))
    cam, cls, probs = grad_cam(ThermalCNN(), torch.from_numpy(preprocess(temp)))
    assert cam.shape == (128, 128) and 0 <= cam.min() and cam.max() <= 1
    assert 0 <= cls < 4 and abs(probs.sum() - 1) < 1e-5


def test_one_training_step_reduces_the_loss_on_a_batch():
    torch.manual_seed(0)
    model = ThermalCNN()
    x, y = torch.randn(8, 3, 128, 128), torch.randint(0, 4, (8,))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss_fn = torch.nn.CrossEntropyLoss()
    first = loss_fn(model(x), y)
    for _ in range(10):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    assert loss.item() < first.item()
