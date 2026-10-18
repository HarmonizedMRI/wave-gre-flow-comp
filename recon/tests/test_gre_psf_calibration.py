from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


RECON_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RECON_ROOT))

import recon_wave_gre_from_twix_integrated_nifti as native  # noqa: E402


def _quality(length: int) -> dict[str, dict[str, np.ndarray]]:
    """Return uniformly reliable projection evidence for one readout.

    Args:
        length: Oversampled readout length.

    Returns:
        Sin/cos quality vectors accepted by automatic range selection.
    """

    projection = {
        "skipped": np.zeros(length, dtype=bool),
        "valid_pixels": np.full(length, 60, dtype=np.int64),
        "masked_ratio": np.full(length, 0.2, dtype=np.float64),
        "wrapped_rms": np.full(length, 0.08, dtype=np.float64),
    }
    return {"sin": projection, "cos": {**projection}}


class GrePsfCalibrationTests(unittest.TestCase):
    def test_prewhitening_cli_and_resume_identity_are_explicit(self) -> None:
        """Prewhitening should be opt-in and invalidate unwhitened resume."""

        base = ["recon", "--twix", "input.dat", "--seq", "input.seq", "--out", "out"]
        self.assertFalse(native._build_arg_parser().parse_args(base[1:]).prewhiten)
        self.assertTrue(
            native._build_arg_parser().parse_args(base[1:] + ["--prewhiten"]).prewhiten
        )
        default = native._bart_coil_calibration_provenance(0.8, 20)
        whitened = native._bart_coil_calibration_provenance(0.8, 20, True)
        self.assertNotIn("noise_prewhitening", default)
        self.assertTrue(whitened["noise_prewhitening"]["enabled"])

    def test_virtual_coil_count_accepts_all_supported_cli_names(self) -> None:
        """Canonical and compatibility names should configure the same value."""

        base = ["recon", "--twix", "input.dat", "--seq", "input.seq", "--out", "out"]
        for option in ("--coil-compression-channels", "--vcc-channels", "--ncc"):
            with self.subTest(option=option), patch.object(
                sys, "argv", base + [option, "16"]
            ):
                self.assertEqual(native._build_arg_parser().parse_args().ncc, 16)

    def test_no_vcc_cli_disables_compression_and_is_mutually_exclusive(self) -> None:
        """The no-VCC switch should retain all coils and reject a count."""

        base = ["recon", "--twix", "input.dat", "--seq", "input.seq", "--out", "out"]
        for option in ("--no-coil-compression", "--no-vcc"):
            with self.subTest(option=option), patch.object(
                sys, "argv", base + [option]
            ):
                self.assertTrue(
                    native._build_arg_parser().parse_args().no_coil_compression
                )
        with patch.object(
            sys,
            "argv",
            base + ["--no-vcc", "--vcc-channels", "16"],
        ), self.assertRaises(SystemExit):
            native._build_arg_parser().parse_args()

    def test_bart_provenance_records_virtual_coil_count(self) -> None:
        """BART resume identity must distinguish different compression sizes."""

        self.assertEqual(
            native._bart_coil_calibration_provenance(0.5, 16)[
                "coil_compression"
            ],
            {"virtual_coils": 16},
        )
        self.assertEqual(
            native._bart_coil_calibration_provenance(0.5, 0)[
                "coil_compression"
            ],
            {"mode": "identity", "virtual_coils": "all"},
        )

    def test_no_vcc_builds_identity_basis_without_estimating_pca(self) -> None:
        """Disabling compression should preserve every physical channel."""

        logical_acs = torch.ones((4, 2, 2, 3), dtype=torch.complex64)
        cfg = {"Nx": 4, "Nx_os": 8, "os_factor": 2}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            twix = root / "input.dat"
            twix.touch()
            with patch.object(
                native, "_load_logical_integrated_acs", return_value=logical_acs
            ), patch.object(native, "estimate_cc_matrix_coillast") as estimate:
                wcc, returned_acs, ncoil = (
                    native.load_or_generate_coil_compression_for_bart(
                        twix_file=twix,
                        cfg=cfg,
                        out_folder=root,
                        file_tag="",
                        ncc=0,
                        reuse_coil_calib=False,
                    )
                )

            estimate.assert_not_called()
            self.assertEqual(ncoil, 3)
            self.assertIs(returned_acs, logical_acs)
            np.testing.assert_array_equal(wcc, np.eye(3, dtype=np.complex64))
            self.assertTrue(
                (
                    root
                    / "coil_compression_matrix_nccall_roimgcrop-v1.npy"
                ).is_file()
            )

    def test_prewhitening_precedes_identity_or_pca_coil_basis(self) -> None:
        """The saved streaming basis should include whitening before VCC."""

        logical_acs = torch.ones((4, 2, 2, 3), dtype=torch.complex64)
        whitener = np.diag([1.0, 2.0, 3.0]).astype(np.complex64)
        cfg = {"Nx": 4, "Nx_os": 8, "os_factor": 2}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            twix = root / "input.dat"
            twix.touch()
            with patch.object(
                native, "_load_logical_integrated_acs", return_value=logical_acs
            ), patch.object(native, "estimate_cc_matrix_coillast") as estimate:
                basis, _, _ = native.load_or_generate_coil_compression_for_bart(
                    twix_file=twix,
                    cfg=cfg,
                    out_folder=root,
                    file_tag="",
                    ncc=0,
                    reuse_coil_calib=False,
                    noise_whitener=whitener,
                )
            estimate.assert_not_called()
            np.testing.assert_array_equal(basis, whitener)
            self.assertTrue(
                (
                    root
                    / "coil_compression_matrix_nccall_prewhiten-v1_roimgcrop-v1.npy"
                ).is_file()
            )

    def test_integrated_bart_command_forwards_espirit_crop(self) -> None:
        """The integrated BART backend must pass its crop to the wrapper."""

        runtime = {
            "twix_file": Path("/tmp/input.dat"),
            "seq_file": Path("/tmp/input.seq"),
            "espirit_crop": 0.5,
            "resume": False,
            "save_nifti": False,
        }
        with patch.object(native.subprocess, "run") as run:
            native._run_bart_reconstruction(
                bart_input_folder=Path("/tmp/bart_inputs"),
                bart_output_folder=Path("/tmp/bart_output"),
                runtime=runtime,
            )

        command = run.call_args.args[0]
        crop_index = command.index("--espirit-crop")
        self.assertEqual(command[crop_index + 1], "0.5")
        run.assert_called_once_with(command, check=True)

    def test_integrated_bart_command_forwards_wavelet_regularization(self) -> None:
        """The integrated CLI should pass a requested BART wavelet weight."""

        runtime = {
            "twix_file": Path("/tmp/input.dat"),
            "seq_file": Path("/tmp/input.seq"),
            "espirit_crop": 0.8,
            "resume": True,
            "save_nifti": False,
            "wavelet_regularization": 0.002,
        }
        with patch.object(native.subprocess, "run") as run:
            native._run_bart_reconstruction(
                bart_input_folder=Path("/tmp/bart_inputs"),
                bart_output_folder=Path("/tmp/bart_output"),
                runtime=runtime,
            )
        command = run.call_args.args[0]
        self.assertNotIn("--resume", command)
        start = command.index("--wave-options")
        self.assertEqual(
            command[start : start + 8],
            [
                "--wave-options",
                "-w",
                "-r",
                "0.002",
                "-f",
                "-g",
                "--end-wave-options",
                "--skip-nifti",
            ],
        )

    def test_integrated_cartesian_command_forwards_espirit_crop(self) -> None:
        """The no-wave BART backend must pass crop through ecalib options."""

        runtime = {
            "twix_file": Path("/tmp/input.dat"),
            "seq_file": Path("/tmp/input.seq"),
            "espirit_crop": 0.5,
            "resume": False,
            "save_nifti": False,
        }
        with patch.object(native.subprocess, "run") as run:
            native._run_bart_cartesian_reconstruction(
                bart_input_folder=Path("/tmp/bart_inputs"),
                bart_output_folder=Path("/tmp/bart_output"),
                runtime=runtime,
            )

        command = run.call_args.args[0]
        options_index = command.index("--ecalib-options")
        self.assertEqual(
            command[options_index + 1 : options_index + 4],
            ["-c", "0.5", "--end-ecalib-options"],
        )
        run.assert_called_once_with(command, check=True)

    def test_integrated_cartesian_command_forwards_wavelet_regularization(self) -> None:
        """The no-wave BART backend must pass a custom PICS L1 weight."""

        runtime = {
            "twix_file": Path("/tmp/input.dat"),
            "seq_file": Path("/tmp/input.seq"),
            "espirit_crop": 0.5,
            "resume": True,
            "save_nifti": False,
            "wavelet_regularization": 0.002,
        }
        with patch.object(native.subprocess, "run") as run:
            native._run_bart_cartesian_reconstruction(
                bart_input_folder=Path("/tmp/bart_inputs"),
                bart_output_folder=Path("/tmp/bart_output"),
                runtime=runtime,
            )

        command = run.call_args.args[0]
        self.assertNotIn("--resume", command)
        start = command.index("--pics-options")
        self.assertEqual(
            command[start : start + 11],
            [
                "--pics-options",
                "-l1",
                "-r",
                "0.002",
                "--fista",
                "-i",
                "300",
                "-g",
                "-S",
                "--end-pics-options",
                "--skip-nifti",
            ],
        )

    def test_cartesian_readout_crop_matches_full_tensor_operation(self) -> None:
        """Chunked no-wave cropping should preserve every echo and coil."""

        generator = torch.Generator().manual_seed(7)
        real = torch.randn((8, 3, 2, 2, 3), generator=generator)
        imag = torch.randn((8, 3, 2, 2, 3), generator=generator)
        kspace = torch.complex(real, imag)
        expected = native.remove_readout_oversampling_kspace(
            kspace, 2, axis=0
        )

        actual = native._remove_cartesian_readout_oversampling(
            kspace, 2, coil_chunk=1
        )

        self.assertEqual(tuple(actual.shape), (4, 3, 2, 2, 3))
        torch.testing.assert_close(actual, expected)

    def test_config_separates_measured_counts_from_global_label_extents(self) -> None:
        """Sparse global LIN/PAR labels must retain their mapVBVD extents."""

        sequence = self._r4x3_sequence()

        cfg = native._derive_gre_config(sequence)

        self.assertEqual((cfg["Ny_meas"], cfg["Nz_meas"]), (63, 24))
        self.assertEqual(
            (cfg["Ny_label_extent"], cfg["Nz_label_extent"]), (250, 70)
        )

    def test_geometry_diagnostic_accepts_global_label_extents(self) -> None:
        """R4x3 TWIX extents must not be compared with 63x24 sample counts."""

        cfg = native._derive_gre_config(self._r4x3_sequence())
        twix_info = {
            "FOV": {"readout": 224.0, "phase": 220.0, "slice": 180.0},
            "NormalRAS": [0.0, 0.0, 1.0],
            "ReadoutDirectionRAS": [1.0, 0.0, 0.0],
            "PhaseDirectionRAS": [0.0, 1.0, 0.0],
            "SliceDirectionRAS": [0.0, 0.0, 1.0],
        }
        with patch(
            "utils.nifti_export_twix.make_nifti_affine_from_twix",
            return_value=(None, None, twix_info),
        ):
            result = native._report_seq_twix_geometry(
                twix_file=Path("input.dat"),
                cfg=cfg,
                received_image_shape=(1680, 250, 70, 2, 32),
                voxel_size_mm=(224 / 420, 220 / 250, 180 / 72),
                twix_array_axis_roles=("readout", "phase", "slice"),
                twix_array_axis_flips=(False, False, False),
                twix_coord_system="LPS",
                twix_inplane_rot_sign=-1.0,
            )

        self.assertTrue(result["Passed"])
        checks = result["MatrixChecks"]
        self.assertEqual(checks["ExpectedLINMeasured"], 63)
        self.assertEqual(checks["ExpectedPARMeasured"], 24)
        self.assertEqual(checks["ExpectedLINLabelExtent"], 250)
        self.assertEqual(checks["ExpectedPARLabelExtent"], 70)

    def test_config_rejects_inconsistent_measured_counts(self) -> None:
        """Definitions must match the centered accelerated label pattern."""

        with self.assertRaisesRegex(ValueError, "Measured PE counts disagree"):
            native._derive_gre_config(
                SimpleNamespace(
                    definitions={
                        "OrientationMapping": "TRA",
                        "Nx": 8,
                        "Ny": 10,
                        "Nz": 8,
                        "ReadoutOversamplingFactor": 4,
                        "FOV": [0.2, 0.2, 0.2],
                        "Nechoes": 1,
                        "TE": [0.01],
                        "Averages": 1,
                        "Ry": 3,
                        "Rz": 2,
                        "Ny_meas": 4,
                        "Nz_meas": 3,
                    }
                )
            )

    @staticmethod
    def _r4x3_sequence() -> SimpleNamespace:
        """Return the generated R4x3 GRE definition contract."""

        return SimpleNamespace(
            definitions={
                "OrientationMapping": "TRA",
                "Nx": 420,
                "Ny": 250,
                "Nz": 72,
                "Nx_os": 1680,
                "ReadoutOversamplingFactor": 4,
                "FOV": [0.224, 0.220, 0.180],
                "Nechoes": 2,
                "TE": [0.00709, 0.01597],
                "Averages": 1,
                "Ry": 4,
                "Rz": 3,
                "Ny_meas": 63,
                "Nz_meas": 24,
                "CalibrationNcalib1": 72,
                "CalibrationNcalib2": 1,
                "CalibrationNacs": 32,
                "CalibrationNSets": 5,
                "CalibrationACSSetID": 4,
                "WaveSinChannel": "y",
                "WaveCosChannel": "z",
                "KspaceOrdering": "negative_to_positive",
                "UseFlowComp": 1,
            }
        )

    @staticmethod
    def _coil_cfg() -> dict[str, object]:
        """Return a compact GRE coil-calibration configuration fixture.

        Returns:
            Configuration with 4x readout oversampling and set-4 ACS.
        """

        return {
            "Nx": 4,
            "Nx_os": 16,
            "Ny": 6,
            "Nz": 6,
            "os_factor": 4,
            "Ncalib1": 2,
            "Nacs": 2,
            "Nsets": 5,
            "ACSSetID": 4,
        }

    @staticmethod
    def _centered_fft(array: np.ndarray) -> np.ndarray:
        """Return a centered orthonormal readout FFT.

        Args:
            array: Complex image with readout first.

        Returns:
            Centered readout k-space.
        """

        return np.fft.fftshift(
            np.fft.fft(
                np.fft.ifftshift(array, axes=(0,)),
                axis=0,
                norm="ortho",
            ),
            axes=(0,),
        )

    def _refscan_with_outside_fov_signal(self) -> tuple[torch.Tensor, np.ndarray]:
        """Build one mock refscan with removable outside-FOV anatomy.

        Returns:
            Refscan tensor and expected logical ACS k-space.
        """

        logical_image = np.zeros((4, 2, 2, 2), dtype=np.complex64)
        logical_image[1:3] = 1.0 + 0.25j
        oversampled_image = np.zeros((16, 2, 2, 2), dtype=np.complex64)
        oversampled_image[6:10] = logical_image
        oversampled_image[1:3] = 25.0
        raw = self._centered_fft(oversampled_image).astype(np.complex64)
        ref = torch.zeros((16, 2, 2, 5, 2), dtype=torch.complex64)
        ref[:, :, :, 4, :] = torch.from_numpy(raw)
        expected = self._centered_fft(logical_image).astype(np.complex64)
        return ref, expected

    def test_logical_integrated_acs_crops_in_image_domain(self) -> None:
        """GRE set-4 ACS must remove outside-FOV signal without wrapping it."""

        ref, expected = self._refscan_with_outside_fov_signal()

        actual = native._logical_integrated_acs(ref, self._coil_cfg())

        self.assertEqual(tuple(actual.shape), (4, 2, 2, 2))
        np.testing.assert_allclose(actual.numpy(), expected, rtol=2e-6, atol=2e-6)

    def test_bart_calibration_uses_alias_free_logical_acs(self) -> None:
        """The BART exporter must embed corrected ACS without RO striding."""

        ref, expected = self._refscan_with_outside_fov_signal()
        with patch.object(native, "load_ref_set", return_value=ref[:, :, :, 4, :]):
            actual = native._build_bart_calibration_kspace(
                twix_file=Path("input.dat"),
                cfg=self._coil_cfg(),
                wcc=np.eye(2, dtype=np.complex64),
            )

        self.assertEqual(actual.shape, (4, 6, 6, 2))
        np.testing.assert_allclose(actual[:, 2:4, 2:4, :], expected, rtol=2e-6, atol=2e-6)
        outside = actual.copy()
        outside[:, 2:4, 2:4, :] = 0
        self.assertEqual(np.count_nonzero(outside), 0)

    def test_coil_cache_is_versioned_and_hash_bound(self) -> None:
        """Corrected caches should reject changed sources or artifacts."""

        ref, _ = self._refscan_with_outside_fov_signal()
        logical = native._logical_integrated_acs(ref, self._coil_cfg())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            twix = root / "input.dat"
            twix.write_bytes(b"mock twix")
            paths = native._coil_cache_paths(root, "", 2, "3d")
            self.assertIn("roimgcrop-v1", paths["wcc"].name)
            np.save(paths["wcc"], np.eye(2, dtype=np.complex64))
            np.save(paths["csm_full"], np.ones((2, 4, 6, 6), dtype=np.complex64))
            contract = native._coil_calibration_contract(
                twix_file=twix,
                cfg=self._coil_cfg(),
                logical_acs=logical,
                ncc=2,
                espirit_calib_mode="3d",
                espirit_crop=0.8,
            )
            native._write_coil_cache_manifest(
                paths["manifest"],
                contract=contract,
                wcc_path=paths["wcc"],
                csm_full_path=paths["csm_full"],
            )
            native._validate_coil_cache_manifest(
                paths["manifest"],
                expected_contract=contract,
                wcc_path=paths["wcc"],
                csm_full_path=paths["csm_full"],
            )

            np.save(paths["wcc"], np.zeros((2, 2), dtype=np.complex64))
            with self.assertRaisesRegex(ValueError, "hashes"):
                native._validate_coil_cache_manifest(
                    paths["manifest"],
                    expected_contract=contract,
                    wcc_path=paths["wcc"],
                    csm_full_path=paths["csm_full"],
                )

    def test_cli_accepts_automatic_or_complete_manual_bounds(self) -> None:
        """Sine-line should use automatic selection when both bounds are absent."""

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sequence = root / "input.seq"
            sequence.write_text("mock sequence\n", encoding="utf-8")
            default = native._collect_runtime_config(
                [
                    "--twix",
                    str(root / "input.dat"),
                    "--seq",
                    str(sequence),
                    "--out",
                    str(root / "default"),
                    "--validate-only",
                ]
            )
            self.assertEqual(default["psf_coefficient_processing"], "smooth")
            self.assertIsNone(default["psf_fit_kx_min"])
            self.assertIsNone(default["psf_fit_kx_max"])
            self.assertEqual(default["reconstruction_backend"], "bart")
            self.assertEqual(default["espirit_crop"], 0.8)
            self.assertTrue(default["resume"])
            self.assertTrue(default["save_bart_inputs"])
            self.assertTrue(default["save_nifti"])

            no_nifti = native._collect_runtime_config(
                [
                    "--twix",
                    str(root / "input.dat"),
                    "--seq",
                    str(sequence),
                    "--out",
                    str(root / "no-nifti"),
                    "--validate-only",
                    "--no-save-nifti",
                ]
            )
            self.assertFalse(no_nifti["save_nifti"])

            no_resume = native._collect_runtime_config(
                [
                    "--twix",
                    str(root / "input.dat"),
                    "--seq",
                    str(sequence),
                    "--out",
                    str(root / "no-resume"),
                    "--validate-only",
                    "--no-resume",
                ]
            )
            self.assertFalse(no_resume["resume"])

            custom_crop = native._collect_runtime_config(
                [
                    "--twix",
                    str(root / "input.dat"),
                    "--seq",
                    str(sequence),
                    "--out",
                    str(root / "custom-crop"),
                    "--validate-only",
                    "--espirit-crop",
                    "0.5",
                ]
            )
            self.assertEqual(custom_crop["espirit_crop"], 0.5)

            automatic = native._collect_runtime_config(
                [
                    "--twix",
                    str(root / "input.dat"),
                    "--seq",
                    str(sequence),
                    "--out",
                    str(root / "automatic"),
                    "--validate-only",
                    "--psf-coefficient-processing",
                    "sine-line",
                ]
            )
            self.assertIsNone(automatic["psf_fit_kx_min"])
            self.assertIsNone(automatic["psf_fit_kx_max"])

            manual = native._collect_runtime_config(
                [
                    "--twix",
                    str(root / "input.dat"),
                    "--seq",
                    str(sequence),
                    "--out",
                    str(root / "manual"),
                    "--validate-only",
                    "--psf-coefficient-processing",
                    "sine-line",
                    "--psf-fit-kx-min",
                    "12",
                    "--psf-fit-kx-max",
                    "180",
                ]
            )
            self.assertEqual(manual["psf_fit_kx_min"], 12)
            self.assertEqual(manual["psf_fit_kx_max"], 180)

            with self.assertRaisesRegex(ValueError, "omit both"):
                native._collect_runtime_config(
                    [
                        "--twix",
                        str(root / "input.dat"),
                        "--seq",
                        str(sequence),
                        "--out",
                        str(root / "invalid"),
                        "--validate-only",
                        "--psf-coefficient-processing",
                        "sine-line",
                        "--psf-fit-kx-min",
                        "12",
                    ]
                )

    def test_automatic_sine_line_uses_quality_and_reports_range(self) -> None:
        """Automatic processing should fit one validated near-global interval."""

        length = 1024
        kx = np.arange(length, dtype=np.float64)
        raw = (
            0.5 * np.sin(2.0 * np.pi * kx / 100.0 + 0.2)
            + 0.0002 * kx
            - 0.1,
            0.8 * np.sin(2.0 * np.pi * kx / 100.0 - 0.4)
            - 0.0001 * kx
            + 0.2,
            0.1 * np.sin(2.0 * np.pi * kx / 100.0 + 0.7)
            + 0.00005 * kx,
        )

        *processed, diagnostics = native._process_psf_coefficients(
            *raw,
            nx_os=length,
            processing="sine-line",
            fit_quality=_quality(length),
            return_diagnostics=True,
        )

        self.assertEqual(len(processed), 3)
        self.assertEqual(diagnostics["fit_range_selection"], "automatic")
        self.assertEqual(diagnostics["kx_range"], [21, 1003])
        self.assertTrue(diagnostics["validation_passed"])
        self.assertEqual(
            diagnostics["range_selection_diagnostics"]["version"], 9
        )

    def test_one_shared_coefficient_fit_builds_all_echo_psfs(self) -> None:
        """All echoes should reuse one coefficient fit and retain trajectories."""

        nx_os = 8
        raw = tuple(torch.zeros(nx_os, dtype=torch.float64) for _ in range(3))
        processed = (
            torch.linspace(0.0, 0.2, nx_os, dtype=torch.float64),
            torch.linspace(0.1, -0.1, nx_os, dtype=torch.float64),
            torch.linspace(-0.05, 0.05, nx_os, dtype=torch.float64),
        )
        evidence = {
            "projection_quality": _quality(nx_os),
            "shared_across_echoes": True,
            "source": "integrated_refscan_projection_calibration",
        }
        diagnostics = {
            "coefficient_processing": "smooth",
            "fit_range_selection": None,
            "kx_range": None,
            "kx_range_convention": "half-open [min, max)",
        }
        trajectories = [
            (np.zeros(nx_os), np.zeros(nx_os)),
            (np.linspace(-0.2, 0.2, nx_os), np.linspace(0.1, -0.1, nx_os)),
        ]
        cfg = {
            "Nx_os": nx_os,
            "Ny": 3,
            "Nz": 2,
            "Necho": 2,
            "yflip": 1,
            "zflip": 1,
        }

        with tempfile.TemporaryDirectory() as folder:
            with (
                patch.object(
                    native,
                    "fit_wave_psf_deviation_from_projection",
                    return_value=(*raw, evidence),
                ) as coefficient_fit,
                patch.object(
                    native,
                    "_process_psf_coefficients",
                    return_value=(*processed, diagnostics.copy()),
                ) as coefficient_processing,
                patch.object(
                    native,
                    "_echo_theoretical_wave_trajectories",
                    return_value=trajectories,
                ),
            ):
                calibrated, theoretical, result = native.generate_calibrated_psfs(
                    twix_file=Path(folder) / "input.dat",
                    image_lines=np.empty((3, 0, nx_os)),
                    calib_lines=np.empty((3, 0, nx_os)),
                    cfg=cfg,
                    out_folder=Path(folder),
                    file_tag="",
                    psf_plot=False,
                    return_diagnostics=True,
                )

        coefficient_fit.assert_called_once()
        coefficient_processing.assert_called_once()
        self.assertEqual(tuple(calibrated.shape), (2, nx_os, 3, 2))
        self.assertEqual(tuple(theoretical.shape), (2, nx_os, 3, 2))
        self.assertFalse(torch.allclose(theoretical[0], theoretical[1]))
        np.testing.assert_allclose(
            (calibrated[0] / theoretical[0]).numpy(),
            (calibrated[1] / theoretical[1]).numpy(),
            atol=1e-6,
        )
        self.assertEqual(result["calibration_scope"]["coefficient_fit_count"], 1)
        self.assertTrue(result["calibration_scope"]["shared_across_echoes"])
        self.assertEqual(
            result["calibration_scope"]["echo_specific_component"],
            "sequence_theoretical_trajectory",
        )


if __name__ == "__main__":
    unittest.main()
