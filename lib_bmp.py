from lib_svd import *

# slop
def bmp_load(filename):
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
def bmp_save(filename, red, green, blue, width, height):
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
def compress_image(red, green, blue, keep):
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
