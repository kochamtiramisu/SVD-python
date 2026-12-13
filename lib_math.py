global pi
pi = 3.141592653589793


# non-slop
def sqrt(value: float) -> float:
   if value < 0.0:
      raise ValueError("sqrt argument is negative")
   return value ** 0.5

# non-slop
def sqrt_safe(value: float) -> float:
   if value < 0.0:
      return 0.0
   return value ** 0.5
 
 
 
 
def sign(x: float) -> int:
   if x == 0:
      return 1
   else:
      return abs(x)/x




# Return a function that clamps a value into [minimum, maximum].
# non-slop
def clip(value: float, minimum: float, maximum: float) -> float:
   if value < minimum:
      return minimum
   if value > maximum:
      return maximum
   else:
      return value



# The trigonometric functions are based on Bhaskhara approximations.
# https://en.wikipedia.org/wiki/Bh%C4%81skara_I%27s_sine_approximation_formula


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
def cos(x: float) -> float:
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
def tan(x: float) -> float:
    c=cos(x)
    if c == 0:
        return 1; # Asymptote, shouldnt matter.
    else:
        return sin(x)/c;
    
# non-slop
def atan(x: float) -> float:
   pi = 3.141592653589793
   x2 = x*x
   return sign(x)*pi*sqrt((sqrt(1+x2)-1)/(4*sqrt(1+x2)+1))
   
# slop
def atan2(y: float, x: float) -> float:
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
def log(x: float) -> float:
    SQRT2      = 1.4142135623730951
    INV_SQRT2  = 0.7071067811865476
    LOG2       = 0.6931471805599453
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
    
    if x <= 0:
        return 0 # Undefined, shouldnt matter
    if x == 1:
        return 0

    # 1. Reduce x to m in [sqrt(2)/2, sqrt(2)] 
    k = 0
    while x >= SQRT2:
        x *= 0.5
        k += 1
    while x < INV_SQRT2:
        x *= 2.0
        k -= 1
    m = x

    # 2. Map m to t in [-1, 1] 
    center    = 1.0606601717798212   # (sqrt(2)/2 + sqrt(2)) / 2
    halfwidth = 0.3535533905932738   # (sqrt(2) - sqrt(2)/2) / 2
    t = (m - center) / halfwidth

    # 3. Chebyshev Sum (Clenshaw's algorithm)
    b_kplus1 = 0.0
    b_kplus2 = 0.0
    for c_k in reversed(LOG_CHEB[1:]):
        b_k = 2.0 * t * b_kplus1 - b_kplus2 + c_k
        b_kplus2 = b_kplus1
        b_kplus1 = b_k
    log_m = LOG_CHEB[0] + t * b_kplus1 - b_kplus2

    # 4. Recombine 
    return k * LOG2 + log_m



# semi-slop
def exp(x: float) -> float:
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


# Sigmoid activation function
# slop
def sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + exp(-z))
    else:
        return exp(z) / (1.0 + exp(z))



# Derivative of sigmoid
# slop
def sigmoid_prime(z: float) -> float:
    s = sigmoid(z)
    return s * (1.0 - s)





