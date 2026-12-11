from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

RECON_ROOT = Path(__file__).resolve().parents[1]
if str(RECON_ROOT) not in sys.path:
    sys.path.insert(0, str(RECON_ROOT))

import recon_wave_gre_from_twix_integrated_nifti as native  # noqa: E402
from utils.sequence_pe_polarity import (  # noqa: E402
    SequencePEPolarity,
    kspace_ordering_mismatches,
    kspace_ordering_sign,
    label_k_sign,
    measure_pe_polarity,
)

DELTA_K_LIN = 1.0 / 0.220
DELTA_K_PAR = 1.0 / 0.180
NX_OS = 4


def _synthetic_adcs(imaging_sign, calibration_sign):
    """Return per-ADC labels and mean k-space for an integrated GRE layout.

    The image block samples an accelerated LIN x PAR grid (SET 0). The
    appended calibration mimics the integrated FLASH module: LIN projections
    (SET 0 and 1), PAR projections (SET 2 and 3) and a centred ACS block
    (SET 4), each with its own label origin, so that a polarity fit across
    SETs would be ambiguous.

    Args:
        imaging_sign: ``(LIN, PAR)`` label polarity of the image ADCs.
        calibration_sign: ``(LIN, PAR)`` label polarity of the calibration ADCs.

    Returns:
        Tuple of the label mapping and the ``(3, n_adc)`` mean k-space array,
        with all image ADCs before the calibration ADCs.
    """
    rows = []

    def add(ref, set_id, lin, par, lin_center, par_center, sign):
        """Append one ADC with physical k from its labels and polarity."""
        k_lin = sign[0] * DELTA_K_LIN * (lin - lin_center)
        k_par = sign[1] * DELTA_K_PAR * (par - par_center)
        # Transverse convention: physical y holds LIN and physical z holds PAR.
        rows.append((ref, set_id, lin, par, 0.0, k_lin, k_par))

    for lin in range(0, 16, 3):
        for par in range(12):
            add(False, 0, lin, par, 8, 6, imaging_sign)
    for set_id in (0, 1):
        for lin in range(8):
            add(True, set_id, lin, 0, 4, 0, calibration_sign)
    for set_id in (2, 3):
        for par in range(8):
            add(True, set_id, 0, par, 0, 4, calibration_sign)
    for lin in range(4):
        for par in range(4):
            add(True, 4, lin, par, 2, 2, calibration_sign)
    table = np.asarray(rows, dtype=np.float64)
    labels = {
        "REF": table[:, 0].astype(bool),
        "SET": table[:, 1].astype(int),
        "LIN": table[:, 2].astype(int),
        "PAR": table[:, 3].astype(int),
    }
    return labels, table[:, 4:7].T.copy()


class SequencePEPolarityMeasurementTests(unittest.TestCase):
    """Measure label polarity from per-ADC labels and k-space positions."""

    def test_generator_layout_measures_shared_negative_to_positive(self) -> None:
        """Image and calibration of the integrated GRE share one polarity."""

        labels, kspace = _synthetic_adcs((1, 1), (1, 1))
        polarity = measure_pe_polarity(labels, kspace)

        self.assertEqual(polarity.imaging, (1, 1))
        self.assertEqual(polarity.calibration, (1, 1))
        self.assertTrue(polarity.shared)

    def test_per_axis_and_per_class_polarity_is_resolved(self) -> None:
        """A reversed calibration axis is measured separately from the image."""

        labels, kspace = _synthetic_adcs((1, 1), (1, -1))
        polarity = measure_pe_polarity(labels, kspace)

        self.assertEqual(polarity.imaging, (1, 1))
        self.assertEqual(polarity.calibration, (1, -1))
        self.assertFalse(polarity.shared)

    def test_groups_with_disagreeing_polarity_are_rejected(self) -> None:
        """A calibration SET with the opposite polarity is unsupported."""

        labels, kspace = _synthetic_adcs((1, 1), (1, 1))
        acs = labels["REF"] & (labels["SET"] == 4)
        kspace[1, acs] *= -1.0
        with self.assertRaisesRegex(ValueError, "disagree"):
            measure_pe_polarity(labels, kspace)

    def test_missing_labels_or_calibration_are_rejected(self) -> None:
        """Integrated sequences must expose REF-labelled calibration ADCs."""

        labels, kspace = _synthetic_adcs((1, 1), (1, 1))
        without_ref = {key: value for key, value in labels.items() if key != "REF"}
        with self.assertRaisesRegex(ValueError, "missing"):
            measure_pe_polarity(without_ref, kspace)

        image_only = dict(labels)
        image_only["REF"] = np.zeros_like(labels["REF"])
        with self.assertRaisesRegex(ValueError, "no calibration ADCs"):
            measure_pe_polarity(image_only, kspace)

        with self.assertRaisesRegex(ValueError, "shape"):
            measure_pe_polarity(labels, kspace[:, :-1])

    def test_label_k_sign_handles_constant_and_nonlinear_groups(self) -> None:
        """Constant labels are uninformative; nonlinear relations are errors."""

        self.assertIsNone(label_k_sign([3, 3, 3], [0.0, 1.0, 2.0]))
        self.assertEqual(label_k_sign([0, 1, 2], [2.0, 1.0, 0.0]), -1)
        with self.assertRaisesRegex(ValueError, "linearly"):
            label_k_sign([0, 1, 2, 3], [0.0, 3.0, -3.0, 0.5])
        with self.assertRaisesRegex(ValueError, "constant"):
            label_k_sign([0, 1, 2], [1.0, 1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "length"):
            label_k_sign([0, 1, 2], [1.0, 2.0])

    def test_polarity_values_are_validated(self) -> None:
        """Only one +/-1 value per PE axis is accepted."""

        with self.assertRaises(ValueError):
            SequencePEPolarity(imaging=(1, 0), calibration=(1, 1))
        with self.assertRaises(ValueError):
            SequencePEPolarity(imaging=(1,), calibration=(1, 1))


class KspaceOrderingDeclarationTests(unittest.TestCase):
    """Compare KspaceOrdering declarations with the measured polarity."""

    def test_ordering_spellings_map_to_signs(self) -> None:
        """Both accepted spellings map to the label polarity."""

        self.assertEqual(kspace_ordering_sign("negative_to_positive"), 1)
        self.assertEqual(kspace_ordering_sign(" Negative-To-Positive "), 1)
        self.assertEqual(kspace_ordering_sign("positive_to_negative"), -1)
        with self.assertRaisesRegex(ValueError, "Unsupported ImageKspaceOrdering"):
            kspace_ordering_sign("centre_out", "ImageKspaceOrdering")

    def test_matching_declarations_give_no_mismatch(self) -> None:
        """A generator-consistent declaration passes for every definition."""

        polarity = SequencePEPolarity(imaging=(1, 1), calibration=(1, 1))
        self.assertEqual(
            kspace_ordering_mismatches(
                polarity,
                "negative_to_positive",
                image_ordering="negative_to_positive",
                calibration_ordering="negative-to-positive",
            ),
            [],
        )

    def test_each_disagreeing_definition_and_class_is_reported(self) -> None:
        """The global and per-class declarations are checked separately."""

        polarity = SequencePEPolarity(imaging=(1, 1), calibration=(1, 1))
        global_mismatch = kspace_ordering_mismatches(polarity, "positive_to_negative")
        self.assertEqual(len(global_mismatch), 2)
        self.assertIn("image LIN/PAR polarity -1/-1", global_mismatch[0])
        self.assertIn("trajectory gives +1/+1", global_mismatch[0])
        self.assertIn("calibration", global_mismatch[1])

        calibration_mismatch = kspace_ordering_mismatches(
            polarity,
            "negative_to_positive",
            calibration_ordering="positive_to_negative",
        )
        self.assertEqual(len(calibration_mismatch), 1)
        self.assertTrue(calibration_mismatch[0].startswith("CalibrationKspaceOrdering"))

    def test_mixed_axis_polarity_never_matches_one_declaration(self) -> None:
        """One declaration covers both axes, so a mixed polarity is a mismatch."""

        polarity = SequencePEPolarity(imaging=(1, -1), calibration=(1, -1))
        for ordering in ("negative_to_positive", "positive_to_negative"):
            self.assertEqual(len(kspace_ordering_mismatches(polarity, ordering)), 2)


class ReconstructionOrderingCheckTests(unittest.TestCase):
    """Exercise the check that runs before every GRE reconstruction."""

    @staticmethod
    def _inputs(imaging_sign, calibration_sign, **definitions):
        """Return sequence, config and trajectory inputs of the recon check.

        Args:
            imaging_sign: ``(LIN, PAR)`` polarity of the image ADCs.
            calibration_sign: ``(LIN, PAR)`` polarity of the calibration ADCs.
            **definitions: Pulseq definitions; ``KspaceOrdering`` defaults to
                ``negative_to_positive``.

        Returns:
            Tuple of a sequence stand-in, the configuration and the image and
            calibration ADC trajectories shaped ``(3, n, NX_OS)``.
        """
        labels, kspace = _synthetic_adcs(imaging_sign, calibration_sign)
        lines = np.repeat(kspace[:, :, None], NX_OS, axis=2)
        n_image = int(np.count_nonzero(~labels["REF"]))
        defs = {"KspaceOrdering": "negative_to_positive", **definitions}
        seq = SimpleNamespace(
            definitions=defs, evaluate_labels=lambda evolution: labels
        )
        cfg = {"defs": defs, "KspaceOrdering": defs["KspaceOrdering"]}
        return seq, cfg, lines[:, :n_image], lines[:, n_image:]

    def _verify(self, inputs, **overrides):
        """Run the recon check and return its result and printed output."""
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = native._verify_kspace_ordering(*inputs, **overrides)
        return result, output.getvalue()

    def test_consistent_sequence_passes_silently(self) -> None:
        """The generator layout passes without warnings."""

        polarity, printed = self._verify(self._inputs((1, 1), (1, 1)))
        self.assertEqual(polarity.calibration, (1, 1))
        self.assertEqual(printed, "")

    def test_wrong_declaration_is_rejected_with_measured_flags(self) -> None:
        """A declaration that contradicts the trajectory stops the recon."""

        inputs = self._inputs((-1, -1), (-1, -1))
        with self.assertRaisesRegex(ValueError, r"--yflip -1 --zflip -1"):
            self._verify(inputs)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            self._verify(inputs, yflip_override=-1)

    def test_explicit_flips_override_a_wrong_declaration_with_warning(self) -> None:
        """Both explicit flags let a mismatched sequence run, with a warning."""

        inputs = self._inputs(
            (1, 1), (1, 1), CalibrationKspaceOrdering="positive_to_negative"
        )
        _, printed = self._verify(inputs, yflip_override=1, zflip_override=1)
        self.assertIn("WARNING: CalibrationKspaceOrdering", printed)

    def test_flags_that_differ_from_the_measurement_are_reported(self) -> None:
        """A consistent sequence still warns about contradicting flags."""

        _, printed = self._verify(
            self._inputs((1, 1), (1, 1)), zflip_override=-1
        )
        self.assertIn("WARNING: --zflip -1 differs", printed)
        self.assertNotIn("--yflip", printed)

    def test_image_and_calibration_must_share_one_polarity(self) -> None:
        """The recon has no refscan reversal, so differing classes are errors."""

        with self.assertRaisesRegex(ValueError, "different directions"):
            self._verify(
                self._inputs((1, 1), (-1, -1)), yflip_override=1, zflip_override=1
            )

    def test_config_derives_default_flips_from_the_declaration(self) -> None:
        """Both orderings set the default PSF signs; unknown values fail."""

        base = {
            "OrientationMapping": "TRA",
            "Nx": 8,
            "Ny": 9,
            "Nz": 6,
            "ReadoutOversamplingFactor": 4,
            "FOV": [0.2, 0.2, 0.2],
            "Nechoes": 1,
            "TE": [0.01],
            "Averages": 1,
            "Ry": 3,
            "Rz": 2,
            "Ny_meas": 3,
            "Nz_meas": 3,
        }
        for ordering, flips in (
            ("negative_to_positive", (1, 1)),
            ("positive_to_negative", (-1, -1)),
        ):
            cfg = native._derive_gre_config(
                SimpleNamespace(definitions={**base, "KspaceOrdering": ordering})
            )
            self.assertEqual((cfg["yflip"], cfg["zflip"]), flips)
        with self.assertRaisesRegex(ValueError, "Unsupported KspaceOrdering"):
            native._derive_gre_config(
                SimpleNamespace(definitions={**base, "KspaceOrdering": "centre_out"})
            )


class SequencePEPolarityPulseqTests(unittest.TestCase):
    """Measure polarity from a small Pulseq sequence of each convention."""

    @staticmethod
    def _build_sequence(imaging_sign, calibration_sign):
        """Build a tiny integrated-like transverse sequence with labelled lines.

        Args:
            imaging_sign: ``(LIN, PAR)`` polarity of the REF-false lines.
            calibration_sign: ``(LIN, PAR)`` polarity of the REF-true lines.

        Returns:
            The ``pypulseq.Sequence``.
        """
        import pypulseq as pp

        system = pp.Opts(max_grad=30, grad_unit="mT/m", max_slew=100, slew_unit="T/m/s")
        seq = pp.Sequence(system)
        rf = pp.make_block_pulse(flip_angle=np.deg2rad(5), duration=2e-4, system=system)
        readout = pp.make_trapezoid("x", flat_area=8 / 0.220, flat_time=1.6e-3, system=system)
        adc = pp.make_adc(num_samples=8, duration=1.6e-3, delay=readout.rise_time, system=system)

        def line(ref, set_id, lin, par, lin_center, par_center, sign):
            """Add excitation, labelled PE prephasers and one readout."""
            seq.add_block(rf)
            gy = pp.make_trapezoid(
                "y", area=sign[0] * DELTA_K_LIN * (lin - lin_center), duration=1e-3, system=system
            )
            gz = pp.make_trapezoid(
                "z", area=sign[1] * DELTA_K_PAR * (par - par_center), duration=1e-3, system=system
            )
            seq.add_block(
                gy,
                gz,
                pp.make_label(type="SET", label="LIN", value=int(lin)),
                pp.make_label(type="SET", label="PAR", value=int(par)),
                pp.make_label(type="SET", label="SET", value=int(set_id)),
                pp.make_label(type="SET", label="REF", value=bool(ref)),
            )
            seq.add_block(readout, adc)

        for lin in range(0, 6, 2):
            for par in range(3):
                line(False, 0, lin, par, 3, 1, imaging_sign)
        for lin in range(4):
            line(True, 0, lin, 0, 2, 0, calibration_sign)
        for par in range(4):
            line(True, 2, 0, par, 0, 2, calibration_sign)
        return seq

    def test_pulseq_labels_and_trajectory_give_the_generator_polarity(self) -> None:
        """Polarity measured from Pulseq events should match the construction."""

        try:
            import pypulseq  # noqa: F401
        except ImportError:  # pragma: no cover - optional in minimal envs
            self.skipTest("pypulseq is not installed")

        for imaging, calibration in (((1, 1), (1, 1)), ((-1, -1), (-1, -1)), ((1, 1), (1, -1))):
            with self.subTest(imaging=imaging, calibration=calibration):
                seq = self._build_sequence(imaging, calibration)
                ktraj_adc = np.asarray(seq.calculate_kspace()[0], dtype=np.float64)
                lines = ktraj_adc.reshape(3, -1, 8)
                polarity = measure_pe_polarity(
                    seq.evaluate_labels(evolution="adc"), lines.mean(axis=-1)
                )
                self.assertEqual(polarity.imaging, imaging)
                self.assertEqual(polarity.calibration, calibration)


if __name__ == "__main__":
    unittest.main()
