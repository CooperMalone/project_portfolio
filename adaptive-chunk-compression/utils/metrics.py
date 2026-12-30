from typing import Any


def calculate_posting_list_size(posting_list: dict) -> int:
    """Calculate uncompressed size of a posting list (4 bytes per position)."""
    total = 0
    for doc_pos in posting_list.values():
        for positions in doc_pos.values():
            total += len(positions) * 4
    return total


def _chunk_data_size(data: Any) -> int:
    if isinstance(data, (bytes, bytearray)):
        return len(data)
    if isinstance(data, list):
        return len(data) * 4
    return len(data)


def calculate_compressed_size(compressed_posting_list: dict) -> int:
    """Calculate compressed posting list size in bytes (including 1-byte adaptive chunk IDs)."""
    total = 0
    for term_docs in compressed_posting_list.values():
        for chunks in term_docs.values():
            if isinstance(chunks, list):
                for chunk in chunks:
                    if isinstance(chunk, dict):
                        total += 1  # 1-byte codec/algorithm identifier per chunk
                        total += _chunk_data_size(chunk.get("data", b""))
                    else:
                        total += _chunk_data_size(chunk)
            elif isinstance(chunks, (bytes, bytearray)):
                total += len(chunks)
    return total


def print_compression_results(
    name: str,
    original_size: int,
    compressed_size: int,
    chunk_size: int,
    elapsed_time: float | None = None,
) -> float:
    """Print compression summary metrics and return the compression ratio."""
    ratio = compressed_size / original_size if original_size > 0 else 0.0
    reduction = 100 * (1 - ratio)

    print(f"\n{name} (chunk_size={chunk_size})")
    print("-" * 60)
    print(f"Original size: {original_size:,} bytes")
    print(f"Compressed size: {compressed_size:,} bytes")
    print(f"Compression ratio: {ratio:.4f}")
    print(f"Size reduction: {reduction:.1f}%")
    if elapsed_time is not None:
        print(f"Compression time: {elapsed_time:.4f}")
    return ratio
