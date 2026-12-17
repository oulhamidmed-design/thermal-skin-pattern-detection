import numpy as np

from thermal.preprocessing import asymmetry, delta_t, preprocess, segment_skin
from thermal.synth import CLASSES, from_png16, make_thermogram, to_png16


def sample(label, seed=0):
    return make_thermogram(label, np.random.default_rng(seed))


def test_png16_roundtrip_keeps_centidegree_precision():
    temp, _ = sample("normal")
    assert np.abs(from_png16(to_png16(temp)) - temp).max() <= 0.01


def test_each_class_is_generated_and_local_anomalies_are_annotated():
    for label in CLASSES:
        temp, box = sample(label)
        assert temp.shape == (128, 128) and 20 < temp.mean() < 36
        assert (box is not None) == (label in ("hotspot", "coldspot"))


def test_segmentation_finds_the_warm_skin_region():
    temp, _ = sample("normal", seed=3)
    mask = segment_skin(temp)
    assert 0.2 < mask.mean() < 0.8  # a large blob, not the whole image
    assert temp[mask > 0].mean() > temp[mask == 0].mean() + 5  # skin warmer than ambient


def test_delta_t_is_centred_on_the_skin_median():
    temp, _ = sample("normal", seed=4)
    mask = segment_skin(temp)
    assert abs(np.median(delta_t(temp, mask)[mask > 0])) < 0.05


def test_asymmetry_channel_is_stronger_for_asymmetric_pattern():
    def score(label, seed):
        temp, _ = sample(label, seed)
        mask = segment_skin(temp)
        return np.abs(asymmetry(delta_t(temp, mask), mask)).mean()

    sym = np.mean([score("normal", s) for s in range(10)])
    asym = np.mean([score("asymmetric", s) for s in range(10)])
    assert asym > 2 * sym


def test_preprocess_output_shape_and_range():
    temp, _ = sample("hotspot")
    x = preprocess(temp, size=96)
    assert x.shape == (3, 96, 96) and x.dtype == np.float32
    assert x.min() >= -1.0001 and x.max() <= 1.0001
