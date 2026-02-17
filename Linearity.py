"""
July 2025 CSE 220 — Similar Practice Problem (Linearity Property of CFT)

Problem:
Let
    x1(t) = Square(t),
    x2(t) = 0.5 * Triangle(t)

Define constants a = 2, b = -1 and construct:
    y(t) = a x1(t) + b x2(t)

Tasks:
1) Compute X1(f), X2(f), and Y(f) numerically using trapezoidal integration only.
2) Verify linearity:
       y(t) = a x1(t) + b x2(t)  <=>  Y(f) = a X1(f) + b X2(f)
3) Plot |Y(f)| vs |aX1(f)+bX2(f)| and their phases.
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


class CompositeSignal(ContinuousSignal):
    def __init__(self, t):
        super().__init__(t)
        self.components = []

    def add_component(self, signal):
        self.components.append(signal)

    def values(self):
        if not self.components:
            return np.zeros_like(self.t)
        total = np.zeros_like(self.t, dtype=float)
        for comp in self.components:
            if hasattr(comp, "values"):
                total += comp.values()
            else:
                total += comp
        return total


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


def main():
    a = 2.0
    b = -1.0

    t = np.linspace(-5, 5, 2500)
    f = np.linspace(-10, 10, 1500)

    gen = SignalGenerator(t)
    x1_t = gen.square(1.0, 1.0)
    x2_t = gen.triangle(0.5, 1.0)

    y_t = a * x1_t + b * x2_t

    cft = CFTAnalyzer(t, f)
    X1_real, X1_imag = cft.compute_cft(x1_t)
    X2_real, X2_imag = cft.compute_cft(x2_t)
    Y_real, Y_imag = cft.compute_cft(y_t)

    Yp_real = a * X1_real + b * X2_real
    Yp_imag = a * X1_imag + b * X2_imag

    Y_mag, Y_phase = magnitude_phase(Y_real, Y_imag)
    Yp_mag, Yp_phase = magnitude_phase(Yp_real, Yp_imag)

    mse_mag = np.mean((Y_mag - Yp_mag) ** 2)
    phase_err = wrap_phase(Y_phase - Yp_phase)
    mse_phase = np.mean(phase_err ** 2)

    print(f"MSE magnitude: {mse_mag:.6e}")
    print(f"MSE phase:     {mse_phase:.6e}")

    plt.figure(figsize=(10, 5))
    plt.plot(f, Y_mag, label=r"$|Y(f)|$")
    plt.plot(f, Yp_mag, "--", label=r"$|aX_1(f)+bX_2(f)|$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Magnitude")
    plt.title("Linearity Verification: Magnitude")
    plt.grid(True)
    plt.legend()

    plt.figure(figsize=(10, 5))
    plt.plot(f, Y_phase, label=r"$\angle Y(f)$")
    plt.plot(f, Yp_phase, "--", label=r"$\angle (aX_1+bX_2)$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Phase (rad)")
    plt.title("Linearity Verification: Phase")
    plt.grid(True)
    plt.legend()

    plt.show()


if __name__ == "__main__":
    main()
