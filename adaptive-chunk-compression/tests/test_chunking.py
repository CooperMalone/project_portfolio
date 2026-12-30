"""Unit tests for FixedChunker, ChunkedPostingList, and AdaptiveChunkedCompressor."""

import pytest

from chunk.adaptiveChunk import AdaptiveChunkedCompressor, AdaptiveChunkedPostingList
from chunk.fixedChunk import ChunkedCompressor, ChunkedPostingList, FixedChunker
from compression.bitPacking import BitPackDecoder, BitPackEncoder
from compression.elias import EliasGammaDecoder, EliasGammaEncoder
from compression.vByte import VByteDecoder, VByteEncoder
from utils.posting_list import gaps_to_positions, positions_to_gaps

GAP_CODECS = {
    "vbyte": (VByteEncoder.encode_gaps, VByteDecoder.decode_gaps),
    "elias": (EliasGammaEncoder.encode_gaps, EliasGammaDecoder.decode_gaps),
    "bitpack": (BitPackEncoder.encode_gaps, BitPackDecoder.decode_gaps),
}

SEQ_CODECS = {
    "vbyte": (VByteEncoder.encode_sequence, VByteDecoder.decode_sequence),
    "elias": (EliasGammaEncoder.encode_sequence, EliasGammaDecoder.decode_sequence),
    "bitpack": (BitPackEncoder.encode_sequence, BitPackDecoder.decode_sequence),
}


class TestFixedChunker:
    def test_invalid_chunk_size_raises(self):
        for bad_size in [0, -1, -100]:
            with pytest.raises(ValueError):
                FixedChunker(bad_size)

    def test_chunk_and_unchunk(self):
        chunker = FixedChunker(3)
        data = [1, 2, 3, 4, 5, 6, 7]
        chunks = chunker.chunk(data)
        assert chunks == [[1, 2, 3], [4, 5, 6], [7]]
        assert chunker.unchunk(chunks) == data

    def test_chunk_empty_and_singleton(self):
        chunker = FixedChunker(4)
        assert chunker.chunk([]) == []
        assert chunker.unchunk([]) == []
        assert chunker.chunk([9]) == [[9]]
        assert chunker.unchunk([[9]]) == [9]

    def test_chunked_compressor_roundtrip(self):
        compressor = ChunkedCompressor(
            FixedChunker(4),
            VByteEncoder.encode_gaps,
            VByteDecoder.decode_gaps,
        )
        positions = [0, 1, 5, 10, 11, 100, 105, 106, 200]
        compressed = compressor.compress_list(positions)
        assert len(compressed) == 3
        assert compressor.decompress_list(compressed) == positions

    def test_chunked_posting_list_roundtrip(self):
        posting_list = {
            "alpha": {1: [0, 2, 4, 6, 8], 2: [5]},
            "beta": {1: [10, 20, 30, 40, 50, 60]},
        }
        for encode_fn, decode_fn in GAP_CODECS.values():
            cpl = ChunkedPostingList(2, encode_fn, decode_fn)
            compressed = cpl.compress(posting_list)
            assert cpl.decompress(compressed) == posting_list


class TestAdaptiveChunkedCompressor:
    def test_roundtrip_various_patterns(self):
        compressor = AdaptiveChunkedCompressor(FixedChunker(8), SEQ_CODECS)
        datasets = [
            [],
            [42],
            [7] * 20,
            list(range(25)),
            [1000 + (i % 4) for i in range(25)],
            [1, 2, 1, 50000, 1, 2, 1000, 1001, 1002, 1003],
        ]
        for data in datasets:
            compressed = compressor.compress_list(data)
            assert compressor.decompress_list(compressed) == data

    def test_choose_codec_matches_compress_list(self):
        compressor = AdaptiveChunkedCompressor(FixedChunker(8), SEQ_CODECS)
        chunk = [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007]
        chosen = compressor.choose_codec(chunk)
        compressed = compressor.compress_list(chunk)
        assert chosen == "bitpack"
        assert compressed[0]["codec"] == chosen

    def test_unknown_codec_in_decompress_raises(self):
        compressor = AdaptiveChunkedCompressor(FixedChunker(4), SEQ_CODECS)
        with pytest.raises(ValueError):
            compressor.decompress_list([{"codec": "unknown", "data": b"\x00"}])

    def test_empty_codecs_raises(self):
        compressor = AdaptiveChunkedCompressor(FixedChunker(4), {})
        with pytest.raises(ValueError):
            compressor.compress_list([1, 2, 3])

    def test_adaptive_posting_list_roundtrip(self):
        posting_list = {
            "dense": {1: list(range(0, 100))},
            "singleton": {2: [77]},
            "mixed": {1: [0, 1, 2, 3, 5000, 5001, 5002, 10000]},
        }
        apl = AdaptiveChunkedPostingList(4, GAP_CODECS)
        compressed = apl.compress(posting_list)
        assert apl.decompress(compressed) == posting_list


class TestGapConversionHelpers:
    def test_positions_and_gaps_roundtrip(self):
        for positions in [[], [0], [5], [0, 2, 5, 10, 100]]:
            gaps = positions_to_gaps(positions)
            assert gaps_to_positions(gaps) == positions
