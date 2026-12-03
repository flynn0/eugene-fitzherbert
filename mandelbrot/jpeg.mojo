"""Pure Mojo baseline JFIF/JPEG encoder for RGB images."""

from std.math import cos


comptime _PI = 3.14159265358979323846
comptime _INV_SQRT2 = 0.70710678118654752440


def _std_zigzag() -> List[Int]:
    var table: List[Int] = [
        0, 1, 8, 16, 9, 2, 3, 10,
        17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63,
    ]
    return table^


def _std_lum_qt() -> List[Int]:
    var table: List[Int] = [
        16, 11, 10, 16, 24, 40, 51, 61,
        12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77,
        24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103, 99,
    ]
    return table^


def _std_chr_qt() -> List[Int]:
    var table: List[Int] = [
        17, 18, 24, 47, 99, 99, 99, 99,
        18, 21, 26, 66, 99, 99, 99, 99,
        24, 26, 56, 99, 99, 99, 99, 99,
        47, 66, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99,
        99, 99, 99, 99, 99, 99, 99, 99,
    ]
    return table^


def _scale_qt(base: List[Int], quality: Int) -> List[Int]:
    var q = quality
    if q < 1:
        q = 1
    elif q > 100:
        q = 100

    var scale = 5000 // q if q < 50 else 200 - q * 2
    var scaled = List[Int](capacity=64)
    for i in range(64):
        var val = (base[i] * scale + 50) // 100
        if val < 1:
            val = 1
        elif val > 255:
            val = 255
        scaled.append(val)
    return scaled^


struct _HuffmanTable(Copyable, Movable):
    var codes: List[Int]
    var lengths: List[Int]

    def __init__(out self, bits: List[Int], vals: List[Int]):
        self.codes = List[Int](capacity=256)
        self.lengths = List[Int](capacity=256)
        for _ in range(256):
            self.codes.append(0)
            self.lengths.append(0)

        var code = 0
        var val_idx = 0
        for bit_len in range(1, 17):
            var count = bits[bit_len - 1]
            for _ in range(count):
                var sym = vals[val_idx]
                self.codes[sym] = code
                self.lengths[sym] = bit_len
                code += 1
                val_idx += 1
            code <<= 1


struct _BitWriter:
    var data: List[UInt8]
    var buffer: Int
    var bit_count: Int

    def __init__(out self, estimated_bytes: Int):
        self.data = List[UInt8](capacity=estimated_bytes)
        self.buffer = 0
        self.bit_count = 0

    def write_byte(mut self, b: Int):
        self.data.append(UInt8(b & 0xFF))

    def write_u16_be(mut self, v: Int):
        self.write_byte((v >> 8) & 0xFF)
        self.write_byte(v & 0xFF)

    def write_bits(mut self, bits: Int, nbits: Int):
        if nbits <= 0:
            return
        self.buffer = (self.buffer << nbits) | (bits & ((1 << nbits) - 1))
        self.bit_count += nbits
        while self.bit_count >= 8:
            self.bit_count -= 8
            var byte_val = (self.buffer >> self.bit_count) & 0xFF
            self.write_byte(byte_val)
            if byte_val == 0xFF:
                self.write_byte(0x00)

    def flush_bits(mut self):
        if self.bit_count > 0:
            var pad = 8 - self.bit_count
            self.write_bits((1 << pad) - 1, pad)
        self.buffer = 0
        self.bit_count = 0

    def finish(deinit self) -> List[UInt8]:
        return self.data^


def _write_dht(
    mut writer: _BitWriter,
    table_class: Int,
    table_id: Int,
    bits: List[Int],
    vals: List[Int],
):
    writer.write_byte(0xFF)
    writer.write_byte(0xC4)
    writer.write_u16_be(2 + 1 + 16 + len(vals))
    writer.write_byte((table_class << 4) | table_id)
    for i in range(16):
        writer.write_byte(bits[i])
    for i in range(len(vals)):
        writer.write_byte(vals[i])


def _write_dqt(mut writer: _BitWriter, table_id: Int, qt: List[Int], zigzag: List[Int]):
    writer.write_byte(0xFF)
    writer.write_byte(0xDB)
    writer.write_u16_be(2 + 1 + 64)
    writer.write_byte(table_id)
    for i in range(64):
        writer.write_byte(qt[zigzag[i]])


def _bit_category_and_bits(val: Int) -> Tuple[Int, Int]:
    if val == 0:
        return (0, 0)
    var abs_v = val if val > 0 else -val
    var bits = 0
    var tmp = abs_v
    while tmp > 0:
        bits += 1
        tmp >>= 1
    var encoded = val if val > 0 else ((1 << bits) - 1 + val)
    return (bits, encoded)


def _encode_block(
    mut writer: _BitWriter,
    block: List[Float64],
    cos_basis: List[Float64],
    qt: List[Int],
    zigzag: List[Int],
    dc_table: _HuffmanTable,
    ac_table: _HuffmanTable,
    mut prev_dc: Int,
    mut temp: List[Float64],
    mut coeffs: List[Int],
):
    # Separable 2D forward DCT: row pass then column pass.
    for r in range(8):
        var row_off = r * 8
        for u in range(8):
            var sum = 0.0
            var basis_off = u * 8
            for x in range(8):
                sum += block[row_off + x] * cos_basis[basis_off + x]
            temp[row_off + u] = sum

    for u in range(8):
        for v in range(8):
            var sum = 0.0
            var basis_off = v * 8
            for y in range(8):
                sum += temp[y * 8 + u] * cos_basis[basis_off + y]
            var q = Float64(qt[v * 8 + u])
            var scaled = sum / q
            var rounded = Int(scaled + 0.5) if scaled >= 0.0 else Int(scaled - 0.5)
            coeffs[v * 8 + u] = rounded

    # DC coefficient (differential encoding)
    var dc = coeffs[0]
    var diff = dc - prev_dc
    prev_dc = dc
    var dc_cat, dc_bits = _bit_category_and_bits(diff)
    writer.write_bits(dc_table.codes[dc_cat], dc_table.lengths[dc_cat])
    writer.write_bits(dc_bits, dc_cat)

    # AC coefficients in ZigZag order with run-length encoding
    var zero_run = 0
    for k in range(1, 64):
        var ac = coeffs[zigzag[k]]
        if ac == 0:
            zero_run += 1
        else:
            while zero_run >= 16:
                writer.write_bits(ac_table.codes[0xF0], ac_table.lengths[0xF0])
                zero_run -= 16
            var ac_cat, ac_bits = _bit_category_and_bits(ac)
            var sym = (zero_run << 4) | ac_cat
            writer.write_bits(ac_table.codes[sym], ac_table.lengths[sym])
            writer.write_bits(ac_bits, ac_cat)
            zero_run = 0

    if zero_run > 0:
        writer.write_bits(ac_table.codes[0x00], ac_table.lengths[0x00])


def encode_rgb_jpeg(
    rgb: List[UInt8],
    width: Int,
    height: Int,
    quality: Int = 92,
) raises -> List[UInt8]:
    """Encode an interleaved RGB buffer (`width * height * 3` bytes) as baseline JPEG."""
    if width < 1 or height < 1:
        raise Error("JPEG width and height must be positive")
    if len(rgb) != width * height * 3:
        raise Error("RGB buffer length does not match width * height * 3")

    var zigzag = _std_zigzag()
    var lum_qt = _scale_qt(_std_lum_qt(), quality)
    var chr_qt = _scale_qt(_std_chr_qt(), quality)

    # Standard JPEG Annex K Huffman tables
    var dc_lum_bits: List[Int] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    var dc_lum_vals: List[Int] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

    var dc_chr_bits: List[Int] = [0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    var dc_chr_vals: List[Int] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

    var ac_lum_bits: List[Int] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125]
    var ac_lum_vals: List[Int] = [
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
        0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
        0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
        0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
        0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16,
        0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
        0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
        0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
        0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
        0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
        0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
        0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
        0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
        0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
        0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
        0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
        0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4,
        0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
        0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA,
        0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
        0xF9, 0xFA,
    ]

    var ac_chr_bits: List[Int] = [0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119]
    var ac_chr_vals: List[Int] = [
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
        0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
        0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
        0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
        0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34,
        0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
        0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38,
        0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
        0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
        0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
        0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
        0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
        0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96,
        0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
        0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4,
        0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
        0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2,
        0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
        0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9,
        0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
        0xF9, 0xFA,
    ]

    var dc_lum_tbl = _HuffmanTable(dc_lum_bits, dc_lum_vals)
    var dc_chr_tbl = _HuffmanTable(dc_chr_bits, dc_chr_vals)
    var ac_lum_tbl = _HuffmanTable(ac_lum_bits, ac_lum_vals)
    var ac_chr_tbl = _HuffmanTable(ac_chr_bits, ac_chr_vals)

    var writer = _BitWriter(width * height // 2 + 1024)

    # SOI
    writer.write_byte(0xFF)
    writer.write_byte(0xD8)

    # APP0 JFIF 1.01
    writer.write_byte(0xFF)
    writer.write_byte(0xE0)
    writer.write_u16_be(16)
    writer.write_byte(0x4A)  # 'J'
    writer.write_byte(0x46)  # 'F'
    writer.write_byte(0x49)  # 'I'
    writer.write_byte(0x46)  # 'F'
    writer.write_byte(0x00)
    writer.write_byte(0x01)
    writer.write_byte(0x01)
    writer.write_byte(0x00)
    writer.write_u16_be(1)
    writer.write_u16_be(1)
    writer.write_byte(0)
    writer.write_byte(0)

    # DQT (Luminance & Chrominance)
    _write_dqt(writer, 0, lum_qt, zigzag)
    _write_dqt(writer, 1, chr_qt, zigzag)

    # SOF0 (Baseline DCT, 4:4:4 YCbCr)
    writer.write_byte(0xFF)
    writer.write_byte(0xC0)
    writer.write_u16_be(8 + 3 * 3)
    writer.write_byte(8)
    writer.write_u16_be(height)
    writer.write_u16_be(width)
    writer.write_byte(3)
    # Component 1: Y
    writer.write_byte(1)
    writer.write_byte(0x11)
    writer.write_byte(0)
    # Component 2: Cb
    writer.write_byte(2)
    writer.write_byte(0x11)
    writer.write_byte(1)
    # Component 3: Cr
    writer.write_byte(3)
    writer.write_byte(0x11)
    writer.write_byte(1)

    # DHT
    _write_dht(writer, 0, 0, dc_lum_bits, dc_lum_vals)
    _write_dht(writer, 1, 0, ac_lum_bits, ac_lum_vals)
    _write_dht(writer, 0, 1, dc_chr_bits, dc_chr_vals)
    _write_dht(writer, 1, 1, ac_chr_bits, ac_chr_vals)

    # SOS
    writer.write_byte(0xFF)
    writer.write_byte(0xDA)
    writer.write_u16_be(6 + 2 * 3)
    writer.write_byte(3)
    writer.write_byte(1)
    writer.write_byte(0x00)
    writer.write_byte(2)
    writer.write_byte(0x11)
    writer.write_byte(3)
    writer.write_byte(0x11)
    writer.write_byte(0x00)
    writer.write_byte(0x3F)
    writer.write_byte(0x00)

    # Precompute 8x8 DCT basis matrix: cos_basis[u * 8 + x]
    var cos_basis = List[Float64](capacity=64)
    for u in range(8):
        var alpha = _INV_SQRT2 if u == 0 else 1.0
        for x in range(8):
            var angle = Float64(2 * x + 1) * Float64(u) * _PI / 16.0
            cos_basis.append(0.5 * alpha * cos(angle))

    var y_block = List[Float64](capacity=64)
    var cb_block = List[Float64](capacity=64)
    var cr_block = List[Float64](capacity=64)
    var dct_temp = List[Float64](capacity=64)
    var dct_coeffs = List[Int](capacity=64)
    for _ in range(64):
        y_block.append(0.0)
        cb_block.append(0.0)
        cr_block.append(0.0)
        dct_temp.append(0.0)
        dct_coeffs.append(0)

    var prev_dc_y = 0
    var prev_dc_cb = 0
    var prev_dc_cr = 0

    for by in range(0, height, 8):
        for bx in range(0, width, 8):
            for dy in range(8):
                var py = by + dy
                if py >= height:
                    py = height - 1
                for dx in range(8):
                    var px = bx + dx
                    if px >= width:
                        px = width - 1
                    var off = (py * width + px) * 3
                    var r = Float64(Int(rgb[off]))
                    var g = Float64(Int(rgb[off + 1]))
                    var b = Float64(Int(rgb[off + 2]))

                    var idx = dy * 8 + dx
                    y_block[idx] = 0.299 * r + 0.587 * g + 0.114 * b - 128.0
                    cb_block[idx] = -0.168736 * r - 0.331264 * g + 0.5 * b
                    cr_block[idx] = 0.5 * r - 0.418688 * g - 0.081312 * b

            _encode_block(writer, y_block, cos_basis, lum_qt, zigzag, dc_lum_tbl, ac_lum_tbl, prev_dc_y, dct_temp, dct_coeffs)
            _encode_block(writer, cb_block, cos_basis, chr_qt, zigzag, dc_chr_tbl, ac_chr_tbl, prev_dc_cb, dct_temp, dct_coeffs)
            _encode_block(writer, cr_block, cos_basis, chr_qt, zigzag, dc_chr_tbl, ac_chr_tbl, prev_dc_cr, dct_temp, dct_coeffs)

    writer.flush_bits()

    # EOI
    writer.write_byte(0xFF)
    writer.write_byte(0xD9)

    return writer^.finish()


def write_jpeg(
    path: String,
    rgb: List[UInt8],
    width: Int,
    height: Int,
    quality: Int = 92,
) raises -> Int:
    """Encode an RGB buffer as JPEG and write it to `path`. Returns bytes written."""
    var encoded = encode_rgb_jpeg(rgb, width, height, quality)
    with open(path, "w") as f:
        f.write_bytes(encoded)
    return len(encoded)
