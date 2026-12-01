
# non-slop
def sqrt(value):
   if value < 0.0:
      raise ValueError("sqrt argument is negative")
   return value ** 0.5

# non-slop
def sqrt_safe(value):
   if value < 0.0:
      return 0.0
   return value ** 0.5
 

global pi
pi = 3.141592653589793


# all below are slop
# all below are chebyshev based

PI      = 3.141592653589793
HALF_PI = 1.5707963267948966
QUARTER_PI = 0.7853981633974483
TWO_PI  = 6.283185307179586
INV_TWO_PI = 0.15915494309189535   # 1 / (2*pi)
TAN_PI_12 = 0.2679491924311227     # tan(pi/12)

def _sin_kernel(x):
    # degree-13 minimax for sin on [-pi/4, pi/4]
    x2 = x * x
    return x * (1.0
        + x2 * (-0.16666666666666666
        + x2 * ( 0.008333333333333333
        + x2 * (-0.0001984126984126984
        + x2 * ( 2.7557319223985893e-06
        + x2 * (-2.505210838544172e-08
        + x2 * ( 1.6059043836821613e-10)))))))

def _cos_kernel(x):
    # degree-14 minimax for cos on [-pi/4, pi/4]
    x2 = x * x
    return (1.0
        + x2 * (-0.5
        + x2 * ( 0.041666666666666664
        + x2 * (-0.001388888888888889
        + x2 * ( 2.48015873015873e-05
        + x2 * (-2.755731922398589e-07
        + x2 * ( 2.08767569878681e-09)))))))

# range reduction
def _reduce(angle):
    k = int(angle * INV_TWO_PI + (0.5 if angle >= 0 else -0.5))
    angle -= k * TWO_PI                 # (-pi, pi]
    if angle > HALF_PI:
        angle = PI - angle              # reflect into [-pi/2, pi/2]
        reflected = True
    elif angle < -HALF_PI:
        angle = -PI - angle
        reflected = True
    else:
        reflected = False
    return angle, reflected

def sin(angle):
    reduced, reflected = _reduce(angle)
    return _sin_kernel(reduced)          # sin(pi - x) = sin(x): no flip

def cos(angle):
    reduced, reflected = _reduce(angle)
    value = _cos_kernel(reduced)
    return -value if reflected else value   # cos(pi - x) = -cos(x): flip

def tan(angle):
    reduced, quadrant = _reduce(angle)
    if quadrant == 0:
        s, c = _sin_kernel(reduced), _cos_kernel(reduced)
    elif quadrant == 1:
        s, c = _cos_kernel(reduced), _sin_kernel(reduced)
    elif quadrant == 3:
        s, c = -_cos_kernel(reduced), _sin_kernel(reduced)
    else:
        s, c = -_sin_kernel(reduced), _cos_kernel(reduced)
    if c == 0.0:
        raise ValueError("tan undefined at this angle")
    return s / c


def _atan_kernel(x):
    # degree-11 minimax for atan on [0, tan(pi/12)]
    x2 = x * x
    return x * (1.0
        + x2 * (-0.3333333333333333
        + x2 * ( 0.19999999999999998
        + x2 * (-0.14285714285714285
        + x2 * ( 0.1111111111111111
        + x2 * (-0.09090909090909091
        + x2 * ( 0.07692307692307693)))))))

def atan(x):
    if x < 0.0:
        return -atan(-x)
    if x > 1.0:
        return HALF_PI - atan(1.0 / x)
    # now 0 <= x <= 1; reduce further via atan(x) = pi/6 + atan((x - tan(pi/6))/(1 + x*tan(pi/6)))
    TAN_PI_6 = 0.5773502691896257
    if x > TAN_PI_12:
        # map into [0, tan(pi/12)]
        y = (x - TAN_PI_6) / (1.0 + x * TAN_PI_6)
        return PI / 6.0 + _atan_kernel(y)
    return _atan_kernel(x)

def atan2(y, x):
    if x > 0.0:
        return atan(y / x)
    if x < 0.0:
        if y >= 0.0:
            return atan(y / x) + PI
        return atan(y / x) - PI
    # x == 0
    if y > 0.0:
        return HALF_PI
    if y < 0.0:
        return -HALF_PI
    raise ValueError("atan2(0, 0) is undefined")
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
 
# log(x) Chebyshev coefficients on [sqrt(2)/2, sqrt(2)], mapped to [-1, 1]
# computed by a Chebyshev fit of log(center + halfwidth * t)
LOG_CHEB = [
     0.029879222639222915,
     0.34314575050761986,
    -0.029437251522859583,
     0.0033670892555642366,
    -0.00043327588861007067,
     5.947071198936805e-05,
    -8.502967541394105e-06,
     1.250467362360124e-06,
    -1.8772799567825608e-07,
     2.8630250585804495e-08,
    -4.420955115335111e-09,
     6.895490672454216e-10,
    -1.0838024736326325e-10,
     1.673763188354119e-11,
]

def _chebyshev_sum(coefficients, t):
    # Clenshaw's algorithm for sum c_k * T_k(t)
    b_kplus1 = 0.0
    b_kplus2 = 0.0
    for c_k in reversed(coefficients[1:]):
        b_k = 2.0 * t * b_kplus1 - b_kplus2 + c_k
        b_kplus2 = b_kplus1
        b_kplus1 = b_k
    return coefficients[0] + t * b_kplus1 - b_kplus2

SQRT2      = 1.4142135623730951
INV_SQRT2  = 0.7071067811865476
LOG2       = 0.6931471805599453


def _reduce_log(x):
    """Return (m in [sqrt(2)/2, sqrt(2)], k) with x = m * 2**k."""
    k = 0
    while x >= SQRT2:
        x *= 0.5
        k += 1
    while x < INV_SQRT2:
        x *= 2.0
        k -= 1
    return x, k
 
 
 
 

def log(x):
   if x <= 0.0:
      raise ValueError("log undefined for non-positive input")
   if x == 1.0:
      return 0.0

   m, k = _reduce_log(x)

   # map m in [sqrt(2)/2, sqrt(2)] to t in [-1, 1]
   center    = 1.0606601717798212   # (sqrt(2)/2 + sqrt(2)) / 2
   halfwidth = 0.3535533905932738   # (sqrt(2) - sqrt(2)/2) / 2
   t = (m - center) / halfwidth

   log_m = _chebyshev_sum(LOG_CHEB, t)
   return k * LOG2 + log_m








