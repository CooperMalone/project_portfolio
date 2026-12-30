import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from chunk.adaptiveChunk import AdaptiveChunkedCompressor
from chunk.fixedChunk import FixedChunker
from compression.bitPacking import BitPackDecoder, BitPackEncoder
from compression.elias import EliasGammaDecoder, EliasGammaEncoder
from compression.vByte import VByteDecoder, VByteEncoder


# =========================
# Dataset Generators
# =========================
def generate_uniform_small(n=10000, max_val=10):
    return [random.randint(0, max_val) for _ in range(n)]


def generate_clustered(n=10000, base=1000, noise=5):
    return [base + random.randint(0, noise) for _ in range(n)]


def generate_sparse_with_outliers(n=10000):
    data = []
    for _ in range(n):
        if random.random() < 0.95:
            data.append(random.randint(1, 5))
        else:
            data.append(random.randint(1000, 100000))
    return data


def generate_monotonic_gaps(n=10000):
    pos = 0
    result = []
    for _ in range(n):
        gap = random.randint(1, 5)
        pos += gap
        result.append(pos)
    return result


def generate_mixed(blocks=10, block_size=1000):
    gens = [
        lambda: generate_uniform_small(block_size),
        lambda: generate_clustered(block_size),
        lambda: generate_sparse_with_outliers(block_size),
        lambda: generate_monotonic_gaps(block_size),
    ]
    return [v for i in range(blocks) for v in gens[i % 4]()]


# =========================
# Size Helpers
# =========================
def get_size(obj):
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, list):
        return len(obj) * 4
    return len(obj)


def adaptive_size(chunks):
    total = 0
    metadata = 0

    for c in chunks:
        total += get_size(c["data"])
        metadata += 1  # 1 byte per chunk

    return total + metadata, metadata


# =========================
# Core Test Function
# =========================
def test_dataset(name, data, chunk_size=128):
    print(f"\n=== {name} ===")

    # ===== Fixed (no chunking) =====
    vbyte = VByteEncoder.encode_sequence(data)
    bitpack = BitPackEncoder.encode_sequence(data)
    elias = EliasGammaEncoder.encode_sequence(data)

    print("\n--- Fixed ---")
    print(f"vByte size: {len(vbyte):,}")
    print(f"BitPack size: {len(bitpack):,}")
    print(f"Elias size: {len(elias):,}")

    # ===== Adaptive (chunked) =====
    chunker = FixedChunker(chunk_size)

    codecs = {
        "vbyte": (VByteEncoder.encode_sequence, VByteDecoder.decode_sequence),
        "bitpack": (BitPackEncoder.encode_sequence, BitPackDecoder.decode_sequence),
        "elias": (EliasGammaEncoder.encode_sequence, EliasGammaDecoder.decode_sequence),
    }

    adaptive = AdaptiveChunkedCompressor(chunker, codecs)

    # ---- Compression timing ----
    start = time.perf_counter()
    compressed_chunks = adaptive.compress_list(data)
    compress_time = time.perf_counter() - start

    # ---- Decompression timing ----
    start = time.perf_counter()
    decompressed = adaptive.decompress_list(compressed_chunks)
    decompress_time = time.perf_counter() - start

    assert decompressed == data

    # ---- Size ----
    total_size, metadata_size = adaptive_size(compressed_chunks)

    print(f"\n--- Adaptive (chunk_size={chunk_size}) ---")
    print(f"Total size: {total_size:,}")
    print(f"Metadata: {metadata_size:,} bytes ({100 * metadata_size / total_size:.2f}%)")

    print(f"Compression time: {compress_time:.6f} sec")
    print(f"Decompression time: {decompress_time:.6f} sec")

    # ===== Winner =====
    fixed_sizes = {
        "vByte": len(vbyte),
        "BitPack": len(bitpack),
        "Elias": len(elias),
        "Adaptive": total_size,
    }

    winner = min(fixed_sizes, key=fixed_sizes.get)
    print(f"\nWinner: {winner}")


# =========================
# Run All Tests
# =========================
def run_all_tests(seed=0):
    random.seed(seed)  # fixed seed so the results table is reproducible
    test_dataset("Uniform Small", generate_uniform_small())
    test_dataset("Clustered", generate_clustered())
    test_dataset("Sparse w/ Outliers", generate_sparse_with_outliers())
    test_dataset("Monotonic Gaps", generate_monotonic_gaps())
    test_dataset("Mixed", generate_mixed())


if __name__ == "__main__":
    run_all_tests()
