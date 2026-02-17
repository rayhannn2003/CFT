import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# Abstract Base Class
# =====================================================
class ContinuousSignal:
    def __init__(self, t):
        self.t = t

    def values(self):
        raise NotImplementedError("Subclasses must implement values().")


# =====================================================
# Signal Generator
# =====================================================
class SignalGenerator(ContinuousSignal):
    def square(self, amplitude, frequency):
        return amplitude * np.sign(np.sin(2 * np.pi * frequency * self.t))

    def triangle(self, amplitude, frequency):
        return (2 * amplitude / np.pi) * np.arcsin(np.sin(2 * np.pi * frequency * self.t))


# =====================================================
# Composite Signal
# =====================================================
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
        for c in self.components:
            if hasattr(c, "values"):
                total += c.values()
            else:
                total += c
        return total


# =====================================================
# Frequency Shift Modifier
# =====================================================
class FrequencyShiftModifier(ContinuousSignal):
    """
    y(t) = x(t) * exp(j2πf0t) = x(t)cos(2πf0t) + j x(t)sin(2πf0t)
    """
    def __init__(self, base_signal: ContinuousSignal, t, f0: float):
        super().__init__(t)
        self.base_signal = base_signal
        self.f0 = f0

    def values(self):
        return self.base_signal.values()

    def y_real_imag(self):
        x_t = self.base_signal.values()
        cos_term = np.cos(2 * np.pi * self.f0 * self.t)
        sin_term = np.sin(2 * np.pi * self.f0 * self.t)
        y_real = x_t * cos_term
        y_imag = x_t * sin_term
        return y_real, y_imag


# =====================================================
# CFT Analyzer
# =====================================================
class CFTAnalyzer:
    """
    For real x(t):
      X(f) = ∫ x(t)cos(2πft)dt - j∫x(t)sin(2πft)dt
    """
    def __init__(self, t, frequencies):
        self.t = t
        self.frequencies = frequencies

    def compute_cft_real_signal(self, x_t):
        real = np.zeros_like(self.frequencies, dtype=float)
        imag = np.zeros_like(self.frequencies, dtype=float)
        for i, f in enumerate(self.frequencies):
            cos_term = np.cos(2 * np.pi * f * self.t)
            sin_term = np.sin(2 * np.pi * f * self.t)
            real[i] = np.trapezoid(x_t * cos_term, self.t)
            imag[i] = -np.trapezoid(x_t * sin_term, self.t)
        return real, imag

    def compute_cft_complex_signal(self, y_real_t, y_imag_t):
        """
        For y(t)=yr + jyi:
        Y(f)=∫(yr+jyi)(cos-j sin)dt
            = ∫(yr cos + yi sin)dt + j∫(yi cos - yr sin)dt
        """
        real = np.zeros_like(self.frequencies, dtype=float)
        imag = np.zeros_like(self.frequencies, dtype=float)
        for i, f in enumerate(self.frequencies):
            cos_term = np.cos(2 * np.pi * f * self.t)
            sin_term = np.sin(2 * np.pi * f * self.t)
            real[i] = np.trapezoid(y_real_t * cos_term + y_imag_t * sin_term, self.t)
            imag[i] = np.trapezoid(y_imag_t * cos_term - y_real_t * sin_term, self.t)
        return real, imag


def magnitude_phase(real, imag):
    mag = np.sqrt(real**2 + imag**2)
    phase = np.arctan2(imag, real)
    return mag, phase

def wrap_phase(phi):
    return (phi + np.pi) % (2 * np.pi) - np.pi


def main():
    # Parameters
    f0 = 4.0

    # Axes
    t = np.linspace(-5, 5, 2500)      # >= 2000
    f = np.linspace(-10, 10, 1500)    # >= 1000

    # x(t) = Square(t) + 0.5*Triangle(t)
    gen = SignalGenerator(t)
    x_signal = CompositeSignal(t)
    x_signal.add_component(gen.square(1.0, 1.0))
    x_signal.add_component(gen.triangle(0.5, 1.0))
    x_t = x_signal.values()

    # y(t) = x(t) e^{j2πf0t}
    mod = FrequencyShiftModifier(x_signal, t, f0)
    y_real_t, y_imag_t = mod.y_real_imag()

    # CFTs
    cft = CFTAnalyzer(t, f)
    X_real, X_imag = cft.compute_cft_real_signal(x_t)
    Y_real, Y_imag = cft.compute_cft_complex_signal(y_real_t, y_imag_t)

    # Predicted Y(f) = X(f - f0)
    f_shift = f - f0
    X_real_shift = np.interp(f_shift, f, X_real, left=0.0, right=0.0)
    X_imag_shift = np.interp(f_shift, f, X_imag, left=0.0, right=0.0)

    # Magnitude / phase
    Y_mag, Y_phase = magnitude_phase(Y_real, Y_imag)
    Xs_mag, Xs_phase = magnitude_phase(X_real_shift, X_imag_shift)

    # MSE
    mse_mag = np.mean((Y_mag - Xs_mag) ** 2)
    phase_err = wrap_phase(Y_phase - Xs_phase)
    mse_phase = np.mean(phase_err ** 2)

    print(f"MSE magnitude: {mse_mag:.6e}")
    print(f"MSE phase:     {mse_phase:.6e}")

    # Plots
    plt.figure(figsize=(10, 5))
    plt.plot(f, Y_mag, label=r"$|Y(f)|$")
    plt.plot(f, Xs_mag, "--", label=r"$|X(f-f_0)|$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Magnitude")
    plt.title("Frequency Shifting Verification: Magnitude")
    plt.grid(True)
    plt.legend()

    plt.figure(figsize=(10, 5))
    plt.plot(f, Y_phase, label=r"$\angle Y(f)$")
    plt.plot(f, Xs_phase, "--", label=r"$\angle X(f-f_0)$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Phase (rad)")
    plt.title("Frequency Shifting Verification: Phase")
    plt.grid(True)
    plt.legend()

    plt.show()


if __name__ == "__main__":
    main()