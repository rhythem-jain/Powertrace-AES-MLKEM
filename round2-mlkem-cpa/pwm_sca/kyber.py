"""Kyber constants and the public (key independent) quantities of Algorithm 1."""
Q = 3329                      # Kyber prime
R = pow(2, 12, Q)             # Montgomery radix used by the design: 2^12 mod q
RINV = pow(R, -1, Q)          # R^-1 mod q  (= 2704)
ZETA = 17                     # primitive 256-th root of unity mod q
HINT_S0, HINT_S1 = 838, 2478  # first two coefficients, given in the challenge PDF


def brv(x: int, bits: int) -> int:
    """Bit reversal of ``x`` on ``bits`` bits."""
    return int(format(x, f"0{bits}b")[::-1], 2)


def omega(p: int) -> int:
    """Twiddle factor (plain, not Montgomery form) used for coefficient pair ``p``.

    Follows the Kyber reference basemul: group i=p//2 uses +zeta_i for the first
    pair and -zeta_i for the second, with zeta_i = 17^(1 + 2*brv6(i)).
    Montgomery(m1, omega*R) == m1*omega, hence the R factor cancels in the model.
    """
    i, e = divmod(p, 2)
    w = pow(ZETA, 1 + 2 * brv(i, 6), Q)
    return (-w) % Q if e else w
