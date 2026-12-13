from lib_math import *

# Returns a pseudorandom integer from 0 to random_mask (0-4'294'967'295)
# Uses the xorshift algorythm
# non-slop
random_state = 74238189423894; # initial seed
random_mask = 0xFFFFFFFF # max range
def random():
   global random_state
   random_state ^= random_state << 13
   random_state ^= random_state >> 17
   random_state ^= random_state << 5
   return random_state & random_mask;
   # Integers in python do not overflow, the masks '& 0xFFFFFFFF' trim the value. 
   
# Returns a pseudorandom float ranged (0,1] based on random().
# Box-Muller needs ln(...) and we cannot do ln(0)
# non-slop
def random_uniform():
   return (random()+1)/(random_mask+1)
   # +0/+1 makes the range [0,1)
   # +1/+1 makes the range (0,1]
   # +1/+2 makes the range (0,1)
   # +1/+0 may return >1
   
# Returns a float value randomly distributed around 0
# Not perfect due to pseudorandom random() used.
# float
# slop
def random_gaussian():
    global random_state
    u1 = random_uniform()
    u2 = random_uniform()
    radius = sqrt(-2.0 * log(u1))
    angle = 2.0 * pi * u2
    return radius * cos(angle)
 
# integer
# non-slop
# TODO: check input validity
#       max<=RANDOM_MASK
# if RANDOM_MASK of comparable size to `delta` then the distribution becomes skewed.
def random_ranged(min,max):
   delta = max - min
   r = random() % delta # limit range
   r = r + min # offset by min
   return r
    
    
    
    
    
    
    
    
    
