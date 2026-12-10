import cv2
import numpy as np
import pytest

from colornet.data.tcc import TCCFrames
from colornet.metrics import sequence_angular_variance, temporal_stability


def test_tcc_step_angles_are_scale_invariant():
    changes = temporal_stability([[2, 0, 0], [5, 0, 0], [0, 1, 0]])
    np.testing.assert_allclose(changes, [0, 90])
    with pytest.raises(ValueError, match="two"):
        temporal_stability([[1, 1, 1]])
    with pytest.raises(ValueError, match="Zero"):
        temporal_stability([[1, 1, 1], [0, 0, 0]])


def test_angular_variance_depends_on_directions_and_ignores_frame_order():
    first, second = [2, 0, 0], [0, 5, 0]
    grouped = [first, first, second, second]
    alternating = [first, second, first, second]
    for frames in (grouped, alternating):
        assert sequence_angular_variance(frames) == pytest.approx(45**2)
    assert temporal_stability(grouped).mean() != temporal_stability(alternating).mean()
    assert sequence_angular_variance([[1, 0, 0], first]) == 0


def test_tcc_reads_only_numbered_test_frames_in_numeric_order(tmp_path):
    sequence = tmp_path / "test/1"
    sequence.mkdir(parents=True)
    (tmp_path / "train/5").mkdir(parents=True)
    bgr = np.full((5, 8, 3), (11, 30, 90), np.uint8)
    for i in range(1, 12):
        cv2.imwrite(str(sequence / f"{i}.png"), bgr)
    for name in ("groundtruth.png", "mask.png", "1.raw"):
        (sequence / name).touch()
    data = TCCFrames(tmp_path, "tinyunet")
    assert [int(p.stem) for p in data.frames] == list(range(1, 12))
    assert data[0].shape == (3, 256, 384)
    np.testing.assert_allclose(data[0][:, 0, 0], np.array([90, 30, 11]) / 255)
    (sequence / "5.png").unlink()
    with pytest.raises(ValueError, match="consecutive"):
        TCCFrames(tmp_path, "hybridcc")


def test_tcc_review_keeps_only_complete_approved_sequences(tmp_path):
    for name in ("1", "2", "3"):
        seq = tmp_path / "test" / name
        seq.mkdir(parents=True)
        for filename in ("01.png", "02.png"):
            (seq / filename).touch()
    manifest = tmp_path / "review.csv"
    manifest.write_text("sequence,decision,frames\n1,uncertain,2\n2,keep,2\n3,exclude,2\n")
    subset = TCCFrames(tmp_path, "ccmnet", manifest)
    assert [p.relative_to(subset.split).as_posix() for p in subset.frames] == [
        "2/01.png",
        "2/02.png",
    ]
    assert subset.input_signature() != TCCFrames(tmp_path, "ccmnet").input_signature()
    signature = subset.input_signature()
    (tmp_path / "test/2/groundtruth.txt").mkdir()
    assert subset.input_signature() == signature
    subset.frames[1].unlink()
    with pytest.raises(ValueError, match="count"):
        TCCFrames(tmp_path, "ccmnet", manifest)


def test_full_tcc_score_uses_only_frame_predictions(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from colornet import evaluation
    from colornet.artifacts import read_json

    for name, count in (("1", 2), ("2", 3)):
        directory = tmp_path / "test" / name
        directory.mkdir(parents=True)
        for i in range(count):
            (directory / f"{i + 1}.png").touch()
    dataset = TCCFrames(tmp_path, "ccmnet")
    points = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1], [0, 0, 1]])
    monkeypatch.setattr(
        evaluation,
        "selected_model",
        lambda *_: ({"checkpoint_sha256": "weight"}, None, False),
    )
    monkeypatch.setattr(evaluation, "predict", lambda *_: points)
    cfg = SimpleNamespace(architecture="ccmnet", tcc_review_manifest=None)
    result = evaluation.add_tcc(cfg, tmp_path, dataset, {"checkpoint_sha256": "weight"})
    assert result["protocol"] == "temporal_stability_only"
    assert result["temporal_stability_deg"]["mean"] == pytest.approx(45)
    assert result["angular_variance_deg2"]["mean"] == pytest.approx(45**2 / 2)
    assert "shot_error_deg" not in result
    assert all(
        set(x) == {"frames", "mean_step_deg", "angular_variance_deg2"}
        for x in result["per_sequence"].values()
    )
    assert read_json(tmp_path / "result.json")["tcc"] == result
