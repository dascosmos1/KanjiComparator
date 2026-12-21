"""
Readers for the ETL Character Database (AIST): ETL8G and ETL9G.

Both are grayscale, 128x127 pixels, 16 gray levels (4 bits/pixel), fixed-size
records of 8199 bytes. Record layout (big endian):

  0-1    serial sheet number  -> used as writer id
  2-3    JIS X 0208 code
  4-11   JIS typical reading (ASCII)
  ...    writer / scan metadata
  image  8128 bytes = 16256 pixels at 4 bits, high nibble first

Official format description: http://etlcdb.db.aist.go.jp/
"""
import os
import re
import struct

import numpy as np

ETL_FORMATS = {
    #        struct layout                           image field index
    'ETL8G': ('>2H8sI4B4H2B30x8128s11x', 14),
    'ETL9G': ('>2H8sI4B4H2B34x8128s7x', 14),
}
RECORD_SIZE = 8199
IMG_W, IMG_H = 128, 127

FILE_RE = re.compile(r'^(ETL8G|ETL9G)_\d+$')


def find_etl_files(root, sources=('ETL8G', 'ETL9G')):
    """Return sorted [(source, path)] for every ETL8G_xx / ETL9G_xx file under root."""
    found = []
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            m = FILE_RE.match(name)
            if m and m.group(1) in sources:
                found.append((m.group(1), os.path.join(dirpath, name)))
    return sorted(found, key=lambda x: (x[0], x[1]))


def jis_to_char(jis):
    """JIS X 0208 code (e.g. 0x3021) -> unicode character, or None."""
    try:
        return bytes([0x80 | (jis >> 8), 0x80 | (jis & 0xFF)]).decode('euc_jp')
    except UnicodeDecodeError:
        return None


def decode_image(raw):
    """8128 packed bytes -> (127, 128) uint8 array in 0..255 (raw ETL polarity)."""
    packed = np.frombuffer(raw, dtype=np.uint8)
    pixels = np.empty(packed.size * 2, dtype=np.uint8)
    pixels[0::2] = packed >> 4
    pixels[1::2] = packed & 0x0F
    return (pixels.reshape(IMG_H, IMG_W) * 17).astype(np.uint8)


def iter_records(path, source):
    """Yield (sheet, char_or_None, image_array) for each record of one ETL file."""
    layout, img_field = ETL_FORMATS[source]
    size = os.path.getsize(path)
    if size % RECORD_SIZE:
        raise ValueError(f'{path}: size {size} is not a multiple of {RECORD_SIZE}; '
                         f'is this really a {source} file?')
    with open(path, 'rb') as f:
        while True:
            buf = f.read(RECORD_SIZE)
            if len(buf) < RECORD_SIZE:
                break
            r = struct.unpack(layout, buf)
            yield r[0], jis_to_char(r[1]), decode_image(r[img_field])


def count_records(path):
    return os.path.getsize(path) // RECORD_SIZE
