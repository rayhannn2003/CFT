import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# Abstract Base Class for Continuous-Time Signals
# =====================================================
class ContinuousSignal:
    """Abstract base class for all continuous-time signals."""

    def __init__(self, t):
        self.t = t

    def values(self):
        raise NotImplementedError("Subclasses must implement values().")


# =====================================================
# Signal Generator Class
# =====================================================
class SignalGenerator(ContinuousSignal):
    """Generates various continuous-time signals on a given time axis."""

    def square(self, amplitude, frequency):
        return amplitude * np.sign(np.sin(2 * np.pi * frequency * self.t))

    def triangle(self, amplitude, frequency):
        return (2 * amplitude / np.pi) * np.arcsin(np.sin(2 * np.pi * frequency * self.t))


# =====================================================
# Composite Signal Class
# =====================================================
class CompositeSignal(ContinuousSignal):
    """Combines multiple signal components into a single composite signal."""

    def __init__(self, t):
        super().__init__(t)
        self.components = []

    def add_component(self, signal):
        self.components.append(signal)

    def values(self):
        if not self.components:
            return np.zeros_like(self.t)
        total = np.zeros_like(self.t, dtype=float)
        for component in self.components:
            if hasattr(component, "values"):
                total = total + component.values()
            else:
                total = total + component
        return total


# =====================================================
# Signal Modifier (phase shift + time compression)
# =====================================================
class SignalModifier(ContinuousSignal):
    """Creates y(t) from x(t) by modulation and time scaling.

    y(t) = x(a t) * exp(j 2 pi f0 t)

    Because complex exponentials must be handled explicitly, we store y(t) as
    real and imaginary parts.
    """

    def __init__(self, base_signal: ContinuousSignal, t, f0: float, a: float):
        super().__init__(t)
        self.base_signal = base_signal
        self.f0 = f0
        self.a = a

    def values(self):
        """Return real-valued base signal x(t) (not used directly for y)."""
        return self.base_signal.values()

    def y_real_imag(self):
        """Return y(t) real and imag arrays."""
        # Time compression: x(a t)
        x_at = np.interp(self.a * self.t, self.base_signal.t, self.base_signal.values(), left=0.0, right=0.0)

        # Modulation: multiply by cos/sin explicitly
        cos_term = np.cos(2 * np.pi * self.f0 * self.t)
        sin_term = np.sin(2 * np.pi * self.f0 * self.t)

        y_real = x_at * cos_term
        y_imag = x_at * sin_term
        return y_real, y_imag


# =====================================================
# Continuous Fourier Transform Analyzer (real/imag split)
# =====================================================
class CFTAnalyzer:
    """Numerical CFT using trapezoidal integration.

    X(f) = ∫ x(t) e^{-j2πft} dt
         = ∫ x(t) cos(2πft) dt  - j ∫ x(t) sin(2πft) dt

    Returns (real, imag) arrays over the provided frequency axis.
    """

    def __init__(self, t, frequencies):
        self.t = t
        self.frequencies = frequencies

    def compute_cft_from_real(self, x_t):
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
    """Wrap phase to (-pi, pi]."""
    return (phi + np.pi) % (2 * np.pi) - np.pi


def main():
    # Given constants
    f0 = 10.0
    a = 10.0

    # Time axis: t in [-5, 5] with at least 2000 samples
    t = np.linspace(-5, 5, 2500)

    # Frequency axis: f in [-10, 10] with at least 1000 samples
    f = np.linspace(-10, 10, 1500)

    # x(t) = Square(t) + Triangle(t)
    gen = SignalGenerator(t)
    x_comp = CompositeSignal(t)
    x_comp.add_component(gen.square(1.0, 1.0))
    x_comp.add_component(gen.triangle(1.0, 1.0))

    x_t = x_comp.values()

    # y(t) = x(a t) * exp(j 2 pi f0 t)
    modifier = SignalModifier(x_comp, t, f0=f0, a=a)
    y_real_t, y_imag_t = modifier.y_real_imag()

    # Compute X(f), Y(f)
    cft = CFTAnalyzer(t, f)
    X_real, X_imag = cft.compute_cft_from_real(x_t)

    Y_real = np.zeros_like(f, dtype=float)
    Y_imag = np.zeros_like(f, dtype=float)
    # For complex y(t) = y_r + j y_i:
    # Y(f) = ∫ (y_r + j y_i)(cos - j sin) dt
    #      = ∫ (y_r cos + y_i sin) dt  + j ∫ (y_i cos - y_r sin) dt
    for i, fi in enumerate(f):
        cos_term = np.cos(2 * np.pi * fi * t)
        sin_term = np.sin(2 * np.pi * fi * t)
        Y_real[i] = np.trapezoid(y_real_t * cos_term + y_imag_t * sin_term, t)
        Y_imag[i] = np.trapezoid(y_imag_t * cos_term - y_real_t * sin_term, t)

    # Predicted relation:
    # If y(t) = x(a t) e^{j2π f0 t}
    # then Y(f) = (1/|a|) X((f - f0)/a)
    f_mapped = (f - f0) / a

    # Interpolate X on mapped frequency axis
    X_real_mapped = np.interp(f_mapped, f, X_real, left=0.0, right=0.0)
    X_imag_mapped = np.interp(f_mapped, f, X_imag, left=0.0, right=0.0)
    X_real_pred = (1.0 / abs(a)) * X_real_mapped
    X_imag_pred = (1.0 / abs(a)) * X_imag_mapped

    # Magnitude/phase
    Y_mag, Y_phase = magnitude_phase(Y_real, Y_imag)
    Xp_mag, Xp_phase = magnitude_phase(X_real_pred, X_imag_pred)

    # Phase comparison needs wrapping
    phase_err = wrap_phase(Y_phase - Xp_phase)

    mse_mag = np.mean((Y_mag - Xp_mag) ** 2)
    mse_phase = np.mean((phase_err) ** 2)

    print(f"MSE magnitude: {mse_mag:.6e}")
    print(f"MSE phase:     {mse_phase:.6e}")

    # Numerical verification plots
    plt.figure(figsize=(10, 5))
    plt.plot(f, Y_mag, label=r"$|Y(f)|$")
    plt.plot(f, Xp_mag, '--', label=r"$\frac{1}{|a|}\,|X((f-f_0)/a)|$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Magnitude")
    plt.title("Magnitude Verification")
    plt.grid(True)
    plt.legend()

    plt.figure(figsize=(10, 5))
    plt.plot(f, Y_phase, label=r"$\angle Y(f)$")
    plt.plot(f, Xp_phase, '--', label=r"$\angle X((f-f_0)/a)$")
    plt.xlabel("Frequency (f)")
    plt.ylabel("Phase (rad)")
    plt.title("Phase Verification")
    plt.grid(True)
    plt.legend()

    plt.show()


if __name__ == "__main__":
    main()
