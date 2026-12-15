from lib_svd import *

# slop
def bmp_load(filename:str) -> tuple[list[float],list[float],list[float],int,int]:
    # Read a BMP file (8-bit grayscale or 24-bit color) from disk.
    # Returns: (red, green, blue, width, height)
    #   - For grayscale, red == green == blue (all the same table).
    #   - Tables are row-major, top-to-bottom, so pixels[row][col].
    with open(filename, "rb") as handle:
        data = handle.read()

    if data[0:2] != b"BM":
        raise ValueError("not a BMP file: missing 'BM' signature")

    pixel_offset   = int.from_bytes(data[10:14], "little")
    width          = int.from_bytes(data[18:22], "little")
    height         = int.from_bytes(data[22:26], "little")
    bits_per_pixel = int.from_bytes(data[28:30], "little")
    compression    = int.from_bytes(data[30:34], "little")

    if compression != 0:
        raise ValueError("only uncompressed BMP supported")

    if bits_per_pixel == 8:
        # 8-bit: one byte per pixel, plus a 1024-byte palette (we ignore it
        # and treat the byte as a grayscale level directly).
        row_pad   = (4 - (width % 4)) % 4
        row_stride = width + row_pad
        red, green, blue = [], [], []
        for row in range(height):
            # BMP rows are stored bottom-to-top, so flip the index.
            source_row = height - 1 - row
            start = pixel_offset + source_row * row_stride
            levels = list(data[start:start + width])
            red.append(levels[:])
            green.append(levels[:])
            blue.append(levels[:])

    elif bits_per_pixel == 24:
        # 24-bit: three bytes per pixel, in B, G, R order, rows padded to 4 bytes.
        row_pad   = (4 - (width * 3) % 4) % 4
        row_stride = width * 3 + row_pad
        red, green, blue = [], [], []
        for row in range(height):
            # BMP rows are stored bottom-to-top, so flip the index.
            source_row = height - 1 - row
            start = pixel_offset + source_row * row_stride
            red_row, green_row, blue_row = [], [], []
            for col in range(width):
                base = start + col * 3
                blue_row.append(data[base])
                green_row.append(data[base + 1])
                red_row.append(data[base + 2])
            red.append(red_row)
            green.append(green_row)
            blue.append(blue_row)

    else:
        raise ValueError(f"unsupported bits per pixel: {bits_per_pixel}")

    return red, green, blue, width, height



# slop
def bmp_save(filename:str, red:list[float], green:list[float], blue:list[float], width:int, height:int) -> None:
    # Write a 24-bit uncompressed BMP file to disk.
    # width and height ARE necessary: the function has no way to know the
    # table dimensions without being told (and width is needed to compute
    # row padding, which depends on width % 4).
    row_pad    = (4 - (width * 3) % 4) % 4
    image_size = (width * 3 + row_pad) * height
    file_size  = 54 + image_size

    header = bytearray()
    # --- 14-byte file header ---
    header += b"BM"
    header += file_size.to_bytes(4, "little")
    header += (0).to_bytes(2, "little")
    header += (0).to_bytes(2, "little")
    header += (54).to_bytes(4, "little")            # no palette, pixels start at 54
    # --- 40-byte info header ---
    header += (40).to_bytes(4, "little")
    header += width.to_bytes(4, "little")
    header += height.to_bytes(4, "little")
    header += (1).to_bytes(2, "little")             # planes
    header += (24).to_bytes(2, "little")            # bits per pixel
    header += (0).to_bytes(4, "little")             # compression = none
    header += image_size.to_bytes(4, "little")
    header += (2835).to_bytes(4, "little")          # ~72 dpi
    header += (2835).to_bytes(4, "little")
    header += (0).to_bytes(4, "little")             # palette colors
    header += (0).to_bytes(4, "little")             # important colors

    body = bytearray()
    for row in range(height - 1, -1, -1):           # BMP rows are bottom-to-top
        for col in range(width):
            # Clamp to 0..255 so out-of-range SVD results don't corrupt the file.
            body.append(max(0, min(255, int(blue[row][col])))  & 0xFF)
            body.append(max(0, min(255, int(green[row][col]))) & 0xFF)
            body.append(max(0, min(255, int(red[row][col])))   & 0xFF)
        body += b"\x00" * row_pad

    with open(filename, "wb") as handle:
        handle.write(header)
        handle.write(body)
        
        
        
# slop
def compress_image(red:list[float], green:list[float], blue:list[float], keep:int) -> tuple[list[float],list[float],list[float]]:
    # Compress a color image by running SVD on each channel independently,
    # keeping only the top `keep` singular values, and rebuilding each channel.
    # Returns: (red_result, green_result, blue_result)
    #
    # The SVD-truncate-rebuild block is written once here and applied to all
    # three channels via the loop, rather than repeated three times.
    channels = (red, green, blue)
    results = []

    for channel in channels:
        print("Compressing next channel...")
        # 1. Decompose this channel: A = U · diag(S) · Vt
        U, singular_values, Vt = svd(channel)

        # 2. Clamp keep to the number of available singular values
        effective_keep = min(keep, len(singular_values))

        # 3. Keep only the top `effective_keep` patterns
        U_kept  = [row[:effective_keep] for row in U]
        S_kept  = singular_values[:effective_keep]
        Vt_kept = Vt[:effective_keep]

        # 4. Rebuild the channel: U_kept · diag(S_kept) · Vt_kept
        rebuilt = matrix_multiply(
            matrix_multiply(U_kept, matrix_diagonal(S_kept)),
            Vt_kept
        )

        # 5. Clamp every value to 0..255 so saving can't overflow a byte
        cleaned = [[max(0, min(255, int(round(value)))) for value in row]
                   for row in rebuilt]

        results.append(cleaned)

    return results[0], results[1], results[2]



# slop
# Stitch (input_vector, target) samples into a 10x10 grayscale grid.
def bmp_stitch_image_grid(samples:list[tuple[list[float],list[float]]], width:int, height:int, GRID_COLS:int=10, GRID_ROWS:int=10, IMG_SIZE=28) -> list[list[float]]:
    # Start with a black canvas (0.0) of the full image_grid size
    image_grid = [[0.0] * width for _ in range(height)]

    for index, (pixels, _) in enumerate(samples):
        # Where does this image go in the 10x10 grid?
        grid_row = index // GRID_COLS
        grid_col = index % GRID_COLS

        # Paste the 28x28 digit into the image_grid at the right offset
        for py in range(IMG_SIZE):
            for px in range(IMG_SIZE):
                image_grid[grid_row * IMG_SIZE + py][grid_col * IMG_SIZE + px] = pixels[py * IMG_SIZE + px]

    return image_grid


# slop
# bmp_save expects 0-255 grayscale values and three channels (R=G=B for grayscale)
# Convert 0.0-1.0 float image_grid into three 0-255 int channel grids.
def image_grid_to_rgb_channels(image_grid:list[list[float]]) -> tuple[list[list[int]],list[list[int]],list[list[int]]]:
    red = []
    green = []
    blue = []
    for row in image_grid:
        r_row, g_row, b_row = [], [], []
        for value in row:
            byte = max(0, min(255, int(round(value * 255))))
            r_row.append(byte)
            g_row.append(byte)
            b_row.append(byte)
        red.append(r_row)
        green.append(g_row)
        blue.append(b_row)
    return red, green, blue
