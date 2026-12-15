# This demo script takes a .bmp input image (the size should be ~100x100px) then decomposes and reconstructs it using SVD.

from lib_svd import *
from lib_bmp import *

red, green, blue, width, height = bmp_load("img.bmp")
print("Loaded img")
svd_report_compression(len(red), len(blue), 10, channel_count=3)

red_result, green_result, blue_result = compress_image(red, green, blue, keep=10)
print("Compresesd img")
bmp_save("compressed.bmp", red_result, green_result, blue_result, width, height)
print("Saved img")











