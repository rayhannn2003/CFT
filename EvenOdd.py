"""
July 2025 CSE 220 — Similar Practice Problem (Even/Odd Property of CFT)

Problem:
Consider two signals:
    x_even(t) = cos(2π t) * Rect(t)
    x_odd(t)  = sin(2π t) * Rect(t)

Tasks:
1) Compute their CFTs numerically using trapezoidal integration only.
2) Verify properties:
   • If x(t) is real and even => X(f) is real and even (imag ≈ 0, real even).
   • If x(t) is real and odd  => X(f) is imaginary and odd (real ≈ 0, imag odd).
3) Plot real/imag components and compute symmetry error metrics.

Constraints:
• Use OOP only, no FFT/DFT.
• Use np.trapezoid() for integrals.
• Use t in [-5, 5] with >= 2000 samples.
• Use f in [-10, 10] with >= 1000 samples.
"""

import numpy as np
import matplotlib.pyplot as plt


class ContinuousSignal:
    def __init__(self, t):
        self.t = t

    def values(self):
        raise NotImplementedError("Subclasses must implement values().")


class SignalGenerator(ContinuousSignal):
    def cosine(self, amplitude, frequency):
        return amplitude * np.cos(2 * np.pi * frequency * self.t)

    def sine(self, amplitude, frequency):
        return amplitude * np.sin(2 * np.pi * frequency * self.t)

    def rectangular(self, width):
        return np.where(np.abs(self.t) <= (width / 2), 1.0, 0.0)


class CFTAnalyzer:
    def __init__(self, t, frequencies):
        self.t = t
        self.frequencies = frequencies

    def compute_cft(self, x_t):
        real = np.zeros_like(self.frequencies, dtype=float)
        imag = np.zeros_like(self.frequencies, dtype=float)
        for i, f in enumerate(self.frequencies):
            cos_term = np.cos(2 * np.pi * f * self.t)
            sin_term = np.sin(2 * np.pi * f * self.t)
            real[i] = np.trapezoid(x_t * cos_term, self.t)
            imag[i] = -np.trapezoid(x_t * sin_term, self.t)
        return real, imag


def evenness_error(arr):
    return np.mean((arr - arr[::-1]) ** 2)


def oddness_error(arr):
    return np.mean((arr + arr[::-1]) ** 2)


def main():
    t = np.linspace(-5, 5, 2500)
    f = np.linspace(-10, 10, 1500)

    gen = SignalGenerator(t)
    window = gen.rectangular(4.0)

    x_even = gen.cosine(1.0, 1.0) * window
    x_odd = gen.sine(1.0, 1.0) * window

    cft = CFTAnalyzer(t, f)
    Xe_real, Xe_imag = cft.compute_cft(x_even)
    Xo_real, Xo_imag = cft.compute_cft(x_odd)

    # Even signal: real even, imag ~ 0
    err_real_even = evenness_error(Xe_real)
    err_imag_zero = np.mean(Xe_imag**2)

    # Odd signal: imag odd, real ~ 0
    err_imag_odd = oddness_error(Xo_imag)
    err_real_zero = np.mean(Xo_real**2)

    print(f"Even signal -> real even error: {err_real_even:.6e}")
    print(f"Even signal -> imag zero error: {err_imag_zero:.6e}")
    print(f"Odd signal  -> imag odd error : {err_imag_odd:.6e}")
    print(f"Odd signal  -> real zero error: {err_real_zero:.6e}")

    plt.figure(figsize=(10, 5))
    plt.plot(f, Xe_real, label="Re{X_even}")
    plt.plot(f, Xe_imag, label="Im{X_even}")
    plt.title("Even Signal Spectrum Components")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.legend()

    plt.figure(figsize=(10, 5))
    plt.plot(f, Xo_real, label="Re{X_odd}")
    plt.plot(f, Xo_imag, label="Im{X_odd}")
    plt.title("Odd Signal Spectrum Components")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Amplitude")
    plt.grid(True)
    plt.legend()

    plt.show()


if __name__ == "__main__":
    main()
