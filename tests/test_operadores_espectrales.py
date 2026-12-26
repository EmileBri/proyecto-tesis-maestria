"""Pruebas matemáticas de invariantes para mezcla espectral 1D (Fourier y Wavelet Haar)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DIR_DEMO = RAIZ / "demo"
if str(DIR_DEMO) not in sys.path:
    sys.path.insert(0, str(DIR_DEMO))

try:
    import torch

    TORCH_OK = True
except ImportError:
    torch = None
    TORCH_OK = False


def haar_1d_suave_sin_d1(x_masked: "torch.Tensor", mask: "torch.Tensor | None" = None) -> "torch.Tensor":
    """Descomposición Haar 1D nivel 1 suprimiendo detalle fino d1 (0 params extra)."""
    a1 = (x_masked[:, 0::2, :] + x_masked[:, 1::2, :]) / math.sqrt(2.0)
    rec = torch.zeros_like(x_masked)
    rec[:, 0::2, :] = a1 / math.sqrt(2.0)
    rec[:, 1::2, :] = a1 / math.sqrt(2.0)
    if mask is not None:
        rec = rec * mask
    return rec


@unittest.skipUnless(TORCH_OK, "PyTorch no instalado en este entorno")
class TestOperadoresEspectrales(unittest.TestCase):
    def test_enmascaramiento_pre_fft_anula_energia_de_padding(self) -> None:
        torch.manual_seed(42)
        seq_len, dim, kc = 128, 32, 64
        hidden = torch.randn(2, seq_len, dim)
        mask = torch.zeros(2, seq_len, 1)
        mask[:, :16, :] = 1.0

        hidden_alt = hidden.clone()
        hidden_alt[:, 16:, :] = 999.0

        spec_a = torch.fft.fft(hidden * mask, dim=1)
        spec_b = torch.fft.fft(hidden_alt * mask, dim=1)
        self.assertTrue(torch.allclose(spec_a, spec_b, atol=1e-6))

        freq_mask = torch.ones((1, seq_len, 1))
        freq_mask[:, kc:, :] = 0.0
        filtrado = spec_a * freq_mask
        self.assertEqual(float(filtrado[:, kc:, :].abs().max()), 0.0)

    def test_wavelet_haar_1d_cero_fuga_en_padding_par_e_impar(self) -> None:
        torch.manual_seed(42)
        hidden = torch.randn(2, 128, 16)

        mask_par = torch.zeros(2, 128, 1)
        mask_par[:, :20, :] = 1.0
        out_par = haar_1d_suave_sin_d1(hidden * mask_par)
        self.assertEqual(float(out_par[:, 20:, :].abs().max()), 0.0)

        # Con longitud impar el par (16, 17) mezcla un token real con [PAD]; re-enmascarar lo corrige.
        mask_impar = torch.zeros(2, 128, 1)
        mask_impar[:, :17, :] = 1.0
        out_impar_sin = haar_1d_suave_sin_d1(hidden * mask_impar)
        out_impar_con = haar_1d_suave_sin_d1(hidden * mask_impar, mask=mask_impar)
        self.assertGreater(float(out_impar_sin[:, 17:, :].abs().max()), 0.0)
        self.assertEqual(float(out_impar_con[:, 17:, :].abs().max()), 0.0)

    def test_bloque_fourier_fnet_controlado_formas_y_gradiente(self) -> None:
        from motor_v5 import FourierFNet1DControlado

        modelo = FourierFNet1DControlado(
            "sentence-transformers/all-MiniLM-L6-v2",
            dropout_p=0.15,
            cutoff_kc=64,
            max_len=128,
        )
        modelo.eval()
        for seq_len in (32, 128):
            ids = torch.randint(0, 1000, (2, seq_len))
            mask = torch.zeros((2, seq_len), dtype=torch.long)
            mask[:, :12] = 1
            logits = modelo(ids, mask)
            self.assertEqual(tuple(logits.shape), (2, 3))
            logits.sum().backward()
            self.assertIsNotNone(modelo.classifier.weight.grad)
            modelo.zero_grad()


if __name__ == "__main__":
    unittest.main()
