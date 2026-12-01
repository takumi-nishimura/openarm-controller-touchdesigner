"""Check the image Jacobian's correction direction, saturation and missing boxes."""

import numpy as np

from evaluation.grip.visual_servo import PlanarVisualServo


def test_visual_servo_returns_toward_the_reference_with_bounded_motion():
    coordinates = np.array([[0, 0], [-0.008, 0], [0.008, 0], [0, -0.008], [0, 0.008]])
    reference = np.array([0.25, 0.65, 0.30, 0.75])
    derivative = np.array([[1.0, -3.0], [2.0, -2.0], [-4.0, 1.0], [-3.0, 1.0]])

    def box(hand):
        values = reference + derivative @ hand
        return dict(zip(("left", "right", "top", "bottom"), values, strict=True))

    servo = PlanarVisualServo.from_probes([box(xy) for xy in coordinates], coordinates)
    np.testing.assert_allclose(
        servo.correction(box([0.003, -0.004])), [-0.0024, 0.0032]
    )
    np.testing.assert_allclose(
        servo.correction(box([0.024, 0.032])), [-0.0072, -0.0096]
    )
    np.testing.assert_array_equal(servo.correction(box([0, 0])), [0, 0])
    np.testing.assert_array_equal(servo.correction(None), [0, 0])


def test_alignment_abstains_on_last_camera_frame_after_visible_frames():
    from evaluation.grip.visual_alignment import align_before_descent

    class Centered:
        def correction(self, _):
            return np.zeros(2)

    observations = iter([{}, {}, None])
    movements = []
    assert (
        align_before_descent(
            Centered(), lambda: next(observations), movements.append, max_moves=2
        )
        == "target_missing"
    )
    assert len(movements) == 2


def test_alignment_requires_a_small_correction_on_the_final_frame():
    from evaluation.grip.visual_alignment import align_before_descent

    class Direct:
        def correction(self, box):
            return np.array(box)

    assert (
        align_before_descent(Direct(), lambda: [0.006, 0], lambda _: None, max_moves=0)
        == "residual_too_large"
    )
    assert (
        align_before_descent(Direct(), lambda: [0.003, 0], lambda _: None, max_moves=0)
        == "aligned"
    )
