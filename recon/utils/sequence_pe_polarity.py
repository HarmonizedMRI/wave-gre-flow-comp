"""Phase-encode label polarity of integrated Wave-GRE sequences.

The integrated Wave-GRE sequence writes its LIN and PAR labels into the TWIX
MDH counters, and declares the direction in which they traverse k-space in the
``KspaceOrdering`` definition (optionally refined by ``ImageKspaceOrdering``
and ``CalibrationKspaceOrdering``). The reconstruction derives its default PSF
signs (``yflip``/``zflip``) from that declaration and assumes that image and
calibration readouts share one ordering.

This module measures the polarity d(k)/d(label) of each PE axis directly from
the Pulseq labels and ADC trajectory, so that a declaration that disagrees with
the actual phase encoding is detected before the reconstruction starts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

PE_AXES = ("LIN", "PAR")

# Physical gradient channel (0 = x, 1 = y, 2 = z) of each logical PE axis in
# the transverse convention: LIN = physical y, PAR = physical z.
TRA_PE_PHYSICAL_AXIS_INDEX = {"LIN": 1, "PAR": 2}

# Minimum |correlation| between label and k-space position within one ADC
# group. Integrated sequences give |r| = 1 to numerical precision.
MIN_ABS_LABEL_K_CORRELATION = 0.99

# Label polarity implied by each accepted KspaceOrdering declaration.
KSPACE_ORDERING_SIGNS = {
    "negative_to_positive": 1,
    "negative-to-positive": 1,
    "positive_to_negative": -1,
    "positive-to-negative": -1,
}


@dataclass(frozen=True)
class SequencePEPolarity:
    """Measured LIN/PAR label polarity of the image and calibration readouts.

    Attributes:
        imaging: ``(LIN, PAR)`` signs of d(k)/d(label) for image readouts
            (REF label false).
        calibration: ``(LIN, PAR)`` signs of d(k)/d(label) for the integrated
            FLASH calibration readouts (REF label true).
    """

    imaging: tuple[int, int]
    calibration: tuple[int, int]

    def __post_init__(self) -> None:
        """Validate that every stored polarity is +1 or -1.

        Raises:
            ValueError: If a polarity tuple does not hold one +/-1 per axis.
        """
        for name in ("imaging", "calibration"):
            values = tuple(getattr(self, name))
            if len(values) != len(PE_AXES) or any(v not in (-1, 1) for v in values):
                raise ValueError(
                    f"{name} polarity must hold one +/-1 value per PE axis; "
                    f"received {values!r}."
                )

    @property
    def shared(self) -> bool:
        """Return whether image and calibration readouts share one polarity."""
        return tuple(self.imaging) == tuple(self.calibration)


def kspace_ordering_sign(value: Any, name: str = "KspaceOrdering") -> int:
    """Return the label polarity implied by a k-space ordering declaration.

    Args:
        value: Declaration such as ``negative_to_positive``.
        name: Definition name used in error messages.

    Returns:
        ``+1`` for negative-to-positive and ``-1`` for positive-to-negative.

    Raises:
        ValueError: If the declaration is not one of the accepted spellings.
    """
    key = str(value).strip().lower()
    if key not in KSPACE_ORDERING_SIGNS:
        raise ValueError(
            f"Unsupported {name}. Expected 'negative_to_positive' or "
            f"'positive_to_negative', got {value!r}."
        )
    return KSPACE_ORDERING_SIGNS[key]


def kspace_ordering_mismatches(
    polarity: SequencePEPolarity,
    kspace_ordering: Any,
    *,
    image_ordering: Any | None = None,
    calibration_ordering: Any | None = None,
) -> list[str]:
    """Compare declared k-space orderings with the measured label polarity.

    ``KspaceOrdering`` applies to both readout classes. ``ImageKspaceOrdering``
    and ``CalibrationKspaceOrdering``, when present, must agree with the
    measured polarity of their own class as well.

    Args:
        polarity: Measured polarity of the sequence.
        kspace_ordering: Value of the ``KspaceOrdering`` definition.
        image_ordering: Optional ``ImageKspaceOrdering`` value.
        calibration_ordering: Optional ``CalibrationKspaceOrdering`` value.

    Returns:
        One readable description per disagreeing (definition, readout class)
        pair; an empty list when every declaration matches.

    Raises:
        ValueError: If a declaration is not an accepted spelling.
    """
    checks = [
        ("KspaceOrdering", kspace_ordering, "image", polarity.imaging),
        ("KspaceOrdering", kspace_ordering, "calibration", polarity.calibration),
    ]
    if image_ordering is not None:
        checks.append(
            ("ImageKspaceOrdering", image_ordering, "image", polarity.imaging)
        )
    if calibration_ordering is not None:
        checks.append(
            (
                "CalibrationKspaceOrdering",
                calibration_ordering,
                "calibration",
                polarity.calibration,
            )
        )

    mismatches = []
    for name, value, class_name, measured in checks:
        declared = kspace_ordering_sign(value, name)
        if any(int(sign) != declared for sign in measured):
            axes = "/".join(PE_AXES)
            expected = "/".join(f"{declared:+d}" for _ in PE_AXES)
            actual = "/".join(f"{int(sign):+d}" for sign in measured)
            mismatches.append(
                f"{name}={value!r} implies {class_name} {axes} polarity "
                f"{expected}, but the trajectory gives {actual}"
            )
    return mismatches


def label_k_sign(labels, k_positions, *, min_abs_correlation=MIN_ABS_LABEL_K_CORRELATION):
    """Return the sign of the linear k-space slope against a PE label.

    Args:
        labels: Label value of each ADC in one group.
        k_positions: Mean phase-encode k-space position of the same ADCs.
        min_abs_correlation: Minimum |Pearson r| for an unambiguous sign.

    Returns:
        ``+1`` or ``-1``, or ``None`` when the label is constant in the group
        and therefore carries no polarity information.

    Raises:
        ValueError: If the shapes differ or the relation is not close to linear.
    """
    labels = np.asarray(labels, dtype=np.float64).reshape(-1)
    k_positions = np.asarray(k_positions, dtype=np.float64).reshape(-1)
    if labels.shape != k_positions.shape:
        raise ValueError(
            f"Label and k-space arrays differ in length: {labels.size} vs "
            f"{k_positions.size}."
        )
    if labels.size < 2 or np.ptp(labels) == 0:
        return None
    if np.ptp(k_positions) == 0:
        raise ValueError(
            "PE label varies but the k-space position is constant; the label "
            "does not encode this phase-encode axis."
        )
    correlation = float(np.corrcoef(labels, k_positions)[0, 1])
    if not np.isfinite(correlation) or abs(correlation) < min_abs_correlation:
        raise ValueError(
            "PE label and k-space position are not linearly related "
            f"(|r| = {abs(correlation):.4f} < {min_abs_correlation})."
        )
    return 1 if correlation > 0 else -1


def measure_pe_polarity(
    adc_labels: Mapping[str, Any],
    adc_kspace,
    *,
    physical_axis_index: Mapping[str, int] = TRA_PE_PHYSICAL_AXIS_INDEX,
) -> SequencePEPolarity:
    """Measure image and calibration PE polarity from per-ADC labels and k-space.

    ADCs are split into image (REF false) and calibration (REF true) readouts.
    Each class is further split by its SET label, because the calibration
    SETs use different label origins; the polarity is measured within each
    group and must agree across all informative groups of a class.

    Args:
        adc_labels: Mapping with per-ADC ``REF``, ``LIN``, ``PAR`` and
            optionally ``SET`` label arrays, as returned by
            ``pypulseq.Sequence.evaluate_labels(evolution="adc")``.
        adc_kspace: Array shaped ``(3, n_adc)`` with the mean physical k-space
            position of each ADC.
        physical_axis_index: Physical gradient channel of LIN and PAR.

    Returns:
        The measured :class:`SequencePEPolarity`.

    Raises:
        ValueError: If labels are missing, array sizes differ, a class has no
            informative group, or groups disagree.
    """
    missing = [name for name in ("REF", "LIN", "PAR") if name not in adc_labels]
    if missing:
        raise ValueError(
            f"Sequence ADC labels are missing {missing}; an integrated "
            "Wave-GRE sequence with REF-labelled calibration is required."
        )
    kspace = np.asarray(adc_kspace, dtype=np.float64)
    ref = np.asarray(adc_labels["REF"]).astype(bool).reshape(-1)
    n_adc = ref.size
    if kspace.ndim != 2 or kspace.shape[1] != n_adc:
        raise ValueError(
            f"adc_kspace must have shape (3, {n_adc}); received {kspace.shape}."
        )
    sets = np.asarray(adc_labels.get("SET", np.zeros(n_adc)), dtype=np.int64).reshape(-1)
    if sets.size != n_adc:
        raise ValueError("SET labels and REF labels differ in length.")

    classes = (("image", ~ref), ("calibration", ref))
    for class_name, class_mask in classes:
        if not class_mask.any():
            raise ValueError(
                f"The sequence has no {class_name} ADCs; cannot determine "
                "its phase-encode polarity."
            )

    signs: dict[str, list[int]] = {}
    for class_name, class_mask in classes:
        class_signs = []
        for axis in PE_AXES:
            labels = np.asarray(adc_labels[axis], dtype=np.float64).reshape(-1)
            if labels.size != n_adc:
                raise ValueError(f"{axis} labels and REF labels differ in length.")
            k_axis = kspace[int(physical_axis_index[axis])]
            found = set()
            for set_value in np.unique(sets[class_mask]):
                group = class_mask & (sets == set_value)
                sign = label_k_sign(labels[group], k_axis[group])
                if sign is not None:
                    found.add(sign)
            if not found:
                raise ValueError(
                    f"No {class_name} ADC group varies the {axis} label; "
                    "cannot determine its phase-encode polarity."
                )
            if len(found) > 1:
                raise ValueError(
                    f"{class_name} ADC groups disagree on the {axis} label "
                    "polarity; this sequence layout is not supported."
                )
            class_signs.append(found.pop())
        signs[class_name] = class_signs
    return SequencePEPolarity(
        imaging=tuple(signs["image"]), calibration=tuple(signs["calibration"])
    )
