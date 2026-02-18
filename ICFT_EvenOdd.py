"""
July 2025 CSE 220 — Inverse CFT Property (Even/Odd)

Problem:
Define frequency-domain signals that are purely real-even or purely imaginary-odd,
and reconstruct their time-domain signals using ICFT.

Tasks:
1) Construct a real-even spectrum R(f) and compute x(t) via ICFT.
   Expect x(t) to be real-even.
2) Construct an imaginary-odd spectrum jI(f) and compute x(t) via ICFT.
   Expect x(t) to be real-odd.
3) Report symmetry errors for reconstructed signals.

Constraints:
• OOP only, no FFT/DFT.
• Use np.trapezoid() for integrals.
• t in [-5, 5] with >= 2000 samples, f in [-10, 10] with >= 1000 samples.
"""

import numpy as np
import matplotlib.pyplot as plt


class ICFTAnalyzer:
    def __init__(self, frequencies, t):
        self.frequencies = frequencies
        self.t = t

    def compute_icft(self, X_real, X_imag):
        x_real = np.zeros_like(self.t, dtype=float)
        x_imag = np.zeros_like(self.t, dtype=float)
        for i, ti in enumerate(self.t):
            cos_term = np.cos(2 * np.pi * self.frequencies * ti)
            sin_term = np.sin(2 * np.pi * self.frequencies * ti)
            x_real[i] = np.trapezoid(X_real * cos_term - X_imag * sin_term, self.frequencies)
            x_imag[i] = np.trapezoid(X_real * sin_term + X_imag * cos_term, self.frequencies)
        return x_real, x_imag


def evenness_error(arr):
    return np.mean((arr - arr[::-1]) ** 2)


def oddness_error(arr):
    return np.mean((arr + arr[::-1]) ** 2)


def main():
    t = np.linspace(-5, 5, 2500)
    f = np.linspace(-10, 10, 1500)

    # Real-even spectrum (e.g., Gaussian-like)
    R = np.exp(-0.2 * f**2)
    X_real = R
    X_imag = np.zeros_like(f)

    icft = ICFTAnalyzer(f, t)
    x_real, x_imag = icft.compute_icft(X_real, X_imag)

    err_even = evenness_error(x_real)
    err_imag = np.mean(x_imag**2)

    print(f"Real-even spectrum -> x(t) even error: {err_even:.6e}")
    print(f"Real-even spectrum -> imag energy: {err_imag:.6e}")

    # Imag-odd spectrum
    I = f * np.exp(-0.2 * f**2)
    X_real2 = np.zeros_like(f)
    X_imag2 = I

    x_real2, x_imag2 = icft.compute_icft(X_real2, X_imag2)

    err_odd = oddness_error(x_real2)
    err_imag2 = np.mean(x_imag2**2)

    print(f"Imag-odd spectrum -> x(t) odd error: {err_odd:.6e}")
    print(f"Imag-odd spectrum -> imag energy: {err_imag2:.6e}")

    plt.figure(figsize=(10, 5))
    plt.plot(t, x_real, label="x(t) from real-even spectrum")
    plt.plot(t, x_real2, label="x(t) from imag-odd spectrum")
    plt.xlabel("Time (t)")
    plt.ylabel("Amplitude")
    plt.title("ICFT Even/Odd Reconstruction")
    plt.grid(True)
    plt.legend()

    plt.show()


if __name__ == "__main__":
    main()
