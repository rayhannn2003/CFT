"""
July 2025 CSE 220 — Similar Practice Problem (Multiplication in Time Property of CFT)

Problem:
Let
    x(t) = Square(t),
    h(t) = 0.5 * Triangle(t)

Define:
    y(t) = x(t) h(t)

Tasks:
1) Compute X(f), H(f), and Y(f) numerically using trapezoidal integration only.
2) Verify multiplication property:
       y(t) = x(t) h(t)  <=>  Y(f) = (X * H)(f) = ∫ X(ν) H(f-ν) dν
3) Plot |Y(f)| vs |(X*H)(f)| and their phases.
4) Compute MSE for magnitude and phase.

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
    def square(self, amplitude, frequency):
        return amplitude * np.sign(np.sin(2 * np.pi * frequency * self.t))

    def triangle(self, amplitude, frequency):
        return (2 * amplitude / np.pi) * np.arcsin(np.sin(2 * np.pi * frequency * self.t))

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


def magnitude_phase(real, imag):
    mag = np.sqrt(real**2 + imag**2)
    phase = np.arctan2(imag, real)
    return mag, phase


def wrap_phase(phi):
    return (phi + np.pi) % (2 * np.pi) - np.pi


def convolve_frequency(f, X_real, X_imag, H_real, H_imag):
    """Compute Y(f) = ∫ X(ν) H(f-ν) dν numerically using trapezoid."""
    Y_real = np.zeros_like(f)
    Y_imag = np.zeros_like(f)

    for i, fi in enumerate(f):
        # Map (f - ν) values
        H_real_shift = np.interp(fi - f, f, H_real, left=0.0, right=0.0)
        H_imag_shift = np.interp(fi - f, f, H_imag, left=0.0, right=0.0)

        # Complex product X(ν) * H(f-ν)
        integrand_real = X_real * H_real_shift - X_imag * H_imag_shift
        integrand_imag = X_real * H_imag_shift + X_imag * H_real_shift

        Y_real[i] = np.trapezoid(integrand_real, f)
        Y_imag[i] = np.trapezoid(integrand_imag, f)

    return Y_real, Y_imag


def main():
    t = np.linspace(-5, 5, 2000)
    f = np.linspace(-10, 10, 1200)

    gen = SignalGenerator(t)
    window = gen.rectangular(4.0)
    x_t = gen.square(1.0, 1.0) * window
    h_t = gen.triangle(0.5, 1.0) * window

    y_t = x_t * h_t

    cft = CFTAnalyzer(t, f)
    X_real, X_imag = cft.compute_cft(x_t)
    H_real, H_imag = cft.compute_cft(h_t)
    Y_real, Y_imag = cft.compute_cft(y_t)

    # Predicted Y(f) = (X * H)(f)
    Yp_real, Yp_imag = convolve_frequency(f, X_real, X_imag, H_real, H_imag)

    Y_mag, Y_phase = magnitude_phase(Y_real, Y_imag)
    Yp_mag, Yp_phase = magnitude_phase(Yp_real, Yp_imag)

    mse_mag = np.mean((Y_mag - Yp_mag) ** 2)
    phase_err = wrap_phase(Y_phase - Yp_phase)
    mse_phase = np.mean(phase_err ** 2)

    print(f"MSE magnitude: {mse_mag:.6e}")
    print(f"MSE phase:     {mse_phase:.6e}")

    plt.figure(figsize=(10, 5))
    plt.plot(f, Y_mag, label=r"$|Y(f)|$")
    plt.plot(f, Yp_mag, "--", label=r"$|(X*H)(f)|$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Magnitude")
    plt.title("Multiplication in Time Verification: Magnitude")
    plt.grid(True)
    plt.legend()

    plt.figure(figsize=(10, 5))
    plt.plot(f, Y_phase, label=r"$\angle Y(f)$")
    plt.plot(f, Yp_phase, "--", label=r"$\angle (X*H)$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Phase (rad)")
    plt.title("Multiplication in Time Verification: Phase")
    plt.grid(True)
    plt.legend()

    plt.show()


if __name__ == "__main__":
    main()
