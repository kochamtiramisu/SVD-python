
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
 
def sign(x):
   if x == 0:
      return 1
   else:
      return abs(x)/x

# Return a function that clamps a value into [minimum, maximum].
# non-slop
def clip(value, minimum, maximum):
   if value < minimum:
      return minimum
   if value > maximum:
      return maximum
   else:
      return value



# The trigonometric functions are based on Bhaskhara approximations.
# https://en.wikipedia.org/wiki/Bh%C4%81skara_I%27s_sine_approximation_formula
global pi
pi = 3.141592653589793


# non-slop
def sin(x):
   pi = 3.141592653589793
   pi2 = 9.869604401089358
   quadrant = int((x%(2*pi))//(pi/2)) + 1 
   
   x = x % pi # Rerange angle to [0:pi]
   
   if quadrant == 1 or quadrant == 2:
      return (16*x*(pi-x))/(5*pi2 - 4*x*(pi-x));
   else:
      return -(16*x*(pi-x))/(5*pi2 - 4*x*(pi-x));
  
# non-slop
def cos(x):
   pi = 3.141592653589793
   pi_half = 1.570796326794897
   pi2 = 9.869604401089358
   quadrant = int((x %(2*pi))//(pi/2)) + 1
   
   # Limit angle range to -pi/2:pi/2
   while x < -pi_half:
      x += pi
   while x > pi_half:
      x -= pi
      
   x2 = x*x
   if quadrant == 1 or quadrant == 4:
      return (pi2-4*x2)/(pi2 + x2);
   else:
      return -(pi2-4*x2)/(pi2 + x2);
  
# non-slop
def tan(x):
    c=cos(x)
    if c == 0:
        return 1; # Asymptote, shouldnt matter.
    else:
        return sin(x)/c;
    
# non-slop
def atan(x):
   pi = 3.141592653589793
   x2 = x*x
   return sign(x)*pi*sqrt((sqrt(1+x2)-1)/(4*sqrt(1+x2)+1))
   
# slop
def atan2(y, x):
   pi = 3.141592653589793
   pi_half = 1.570796326794897
    
   if x == 0:
      if y > 0:
         return pi/2
      elif y < 0:
         return -pi/2
      else:
         return 0.0  # Undefined, shouldnt matter.
    
   angle = atan(y/x)
   if x > 0:
      return angle
   else:
      if y >= 0:
         return angle+pi
      else:
         return angle-pi
   
   
   
   
   
   
   




# all below are slop

PI      = 3.141592653589793
HALF_PI = 1.5707963267948966
QUARTER_PI = 0.7853981633974483
TWO_PI  = 6.283185307179586
INV_TWO_PI = 0.15915494309189535   # 1 / (2*pi)
TAN_PI_12 = 0.2679491924311227     # tan(pi/12)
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
     1.673763188354119e-11]
SQRT2      = 1.4142135623730951
INV_SQRT2  = 0.7071067811865476
LOG2       = 0.6931471805599453

def _chebyshev_sum(coefficients, t):
    # Clenshaw's algorithm for sum c_k * T_k(t)
    b_kplus1 = 0.0
    b_kplus2 = 0.0
    for c_k in reversed(coefficients[1:]):
        b_k = 2.0 * t * b_kplus1 - b_kplus2 + c_k
        b_kplus2 = b_kplus1
        b_kplus1 = b_k
    return coefficients[0] + t * b_kplus1 - b_kplus2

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
   if x <= 0:
      return 0 # Undefined, shouldnt matter
   if x == 1:
      return 0

   m, k = _reduce_log(x)

   # map m in [sqrt(2)/2, sqrt(2)] to t in [-1, 1]
   center    = 1.0606601717798212   # (sqrt(2)/2 + sqrt(2)) / 2
   halfwidth = 0.3535533905932738   # (sqrt(2) - sqrt(2)/2) / 2
   t = (m - center) / halfwidth

   log_m = _chebyshev_sum(LOG_CHEB, t)
   return k * LOG2 + log_m





# semi-slop
def exp(x):
    # e^x using a Taylor series (accurate for |x| < 20)
    if x < 0:
        return 1.0 / exp(-x)
    
    # Taylor series: 1 + x + x^2/2! + x^3/3! ...
    result = 1.0
    term = 1.0
    for i in range(1, 30): # 30 iterations is plenty for float precision
        term *= x / i
        result += term
    return result

def sigmoid(z):
    # Sigmoid activation function
    if z >= 0:
        return 1.0 / (1.0 + exp(-z))
    else:
        return exp(z) / (1.0 + exp(z))

def sigmoid_prime(z):
    # Derivative of sigmoid
    s = sigmoid(z)
    return s * (1.0 - s)





