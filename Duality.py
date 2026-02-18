"""
July 2025 CSE 220 — Similar Practice Problem (Duality Property of CFT)

Problem:
Let x(t) be a real signal:
    x(t) = Square(t) + 0.5 * Triangle(t)

Compute its CFT X(f). Duality states:
    If x(t) <=> X(f), then X(t) <=> x(-f)

Tasks:
1) Compute X(f) numerically using trapezoidal integration only.
2) Treat X(f) samples as a time-domain signal X(t) over t = f grid.
3) Compute CTFT of X(t) and verify it matches x(-f).
4) Plot |X_dual(f)| vs |x(-f)| and phases.
5) Compute MSE magnitude and phase.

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

    def compute_cft_complex(self, x_real, x_imag):
        real = np.zeros_like(self.frequencies, dtype=float)
        imag = np.zeros_like(self.frequencies, dtype=float)
        for i, f in enumerate(self.frequencies):
            cos_term = np.cos(2 * np.pi * f * self.t)
            sin_term = np.sin(2 * np.pi * f * self.t)
            real[i] = np.trapezoid(x_real * cos_term + x_imag * sin_term, self.t)
            imag[i] = np.trapezoid(x_imag * cos_term - x_real * sin_term, self.t)
        return real, imag


def magnitude_phase(real, imag):
    mag = np.sqrt(real**2 + imag**2)
    phase = np.arctan2(imag, real)
    return mag, phase


def wrap_phase(phi):
    return (phi + np.pi) % (2 * np.pi) - np.pi


def main():
    t = np.linspace(-5, 5, 2500)
    f = np.linspace(-10, 10, 1500)

    gen = SignalGenerator(t)
    window = gen.rectangular(4.0)

    base = CompositeSignal(t)
    base.add_component(gen.square(1.0, 1.0) * window)
    base.add_component(gen.triangle(0.5, 1.0) * window)

    x_t = base.values()

    # Compute X(f)
    cft = CFTAnalyzer(t, f)
    X_real, X_imag = cft.compute_cft(x_t)

    # Duality: treat X(f) as time-domain signal over t=f
    t_dual = f
    f_dual = t
    cft_dual = CFTAnalyzer(t_dual, f_dual)
    Xdual_real, Xdual_imag = cft_dual.compute_cft_complex(X_real, X_imag)

    # Predicted: Xdual(f) = x(-f)
    x_mapped = np.interp(-f_dual, t, x_t, left=0.0, right=0.0)

    Xd_mag, Xd_phase = magnitude_phase(Xdual_real, Xdual_imag)
    x_mag, x_phase = magnitude_phase(x_mapped, np.zeros_like(x_mapped))

    mse_mag = np.mean((Xd_mag - x_mag) ** 2)
    phase_err = wrap_phase(Xd_phase - x_phase)
    mask = Xd_mag > (1e-3 * np.max(Xd_mag))
    mse_phase = np.mean(phase_err[mask] ** 2)

    print(f"MSE magnitude: {mse_mag:.6e}")
    print(f"MSE phase:     {mse_phase:.6e}")

    plt.figure(figsize=(10, 5))
    plt.plot(f_dual, Xd_mag, label=r"$|X_{dual}(f)|$")
    plt.plot(f_dual, x_mag, "--", label=r"$|x(-f)|$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Magnitude")
    plt.title("Duality Verification: Magnitude")
    plt.grid(True)
    plt.legend()

    plt.figure(figsize=(10, 5))
    plt.plot(f_dual, Xd_phase, label=r"$\angle X_{dual}(f)$")
    plt.plot(f_dual, x_phase, "--", label=r"$\angle x(-f)$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Phase (rad)")
    plt.title("Duality Verification: Phase")
    plt.grid(True)
    plt.legend()

    plt.show()


if __name__ == "__main__":
    main()
