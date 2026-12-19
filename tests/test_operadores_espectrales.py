"""Pruebas matemáticas de invariantes para mezcla espectral 1D (Fourier y Wavelet Haar)."""

from __future__ import annotations

import math
import unittest

try:
    import torch
    import torch.nn.functional as F

    TORCH_OK = True
except ImportError:
    torch = None
    F = None
    TORCH_OK = False


def haar_1d_suave_sin_d1(x_masked: "torch.Tensor") -> "torch.Tensor":
    """Descomposición Haar 1D multinivel suprimiendo detalle fino d1 (0 params extra)."""
    b, seq_len, dim = x_masked.shape
    a1 = (x_masked[:, 0::2, :] + x_masked[:, 1::2, :]) / math.sqrt(2.0)
    # Reconstrucción con d1 = 0 (aproximación pura nivel 1)
    rec = torch.zeros_like(x_masked)
    rec[:, 0::2, :] = a1 / math.sqrt(2.0)
    rec[:, 1::2, :] = a1 / math.sqrt(2.0)
    return rec


@unittest.skipUnless(TORCH_OK, "PyTorch no instalado en este entorno")
class TestOperadoresEspectrales(unittest.TestCase):
    def test_enmascaramiento_pre_fft_anula_energia_de_padding(self) -> None:
        torch.manual_seed(42)
        seq_len, dim, kc = 128, 32, 64
        # Señal real en los primeros 16 tokens; relleno distinto de cero en 16..127
        hidden = torch.randn(2, seq_len, dim)
        mask = torch.zeros(2, seq_len, 1)
        mask[:, :16, :] = 1.0

        # Con máscara previa, el padding no altera el espectro aunque cambie su valor
        hidden_alt = hidden.clone()
        hidden_alt[:, 16:, :] = 999.0

        spec_a = torch.fft.fft(hidden * mask, dim=1)
        spec_b = torch.fft.fft(hidden_alt * mask, dim=1)
        self.assertTrue(torch.allclose(spec_a, spec_b, atol=1e-6))

        # Filtro pasa-bajas Kc=64 anula exactamente frecuencias >= Kc
        freq_mask = torch.ones((1, seq_len, 1))
        freq_mask[:, kc:, :] = 0.0
        filtrado = spec_a * freq_mask
        self.assertEqual(float(filtrado[:, kc:, :].abs().max()), 0.0)

    def test_wavelet_haar_1d_cero_fuga_en_padding(self) -> None:
        torch.manual_seed(42)
        hidden = torch.randn(2, 128, 16)
        mask = torch.zeros(2, 128, 1)
        mask[:, :20, :] = 1.0  # límite par para bloques Haar de tamaño 2

        out = haar_1d_suave_sin_d1(hidden * mask)
        fuga_pad = float(out[:, 20:, :].abs().max())
        self.assertEqual(fuga_pad, 0.0)


if __name__ == "__main__":
    unittest.main()
