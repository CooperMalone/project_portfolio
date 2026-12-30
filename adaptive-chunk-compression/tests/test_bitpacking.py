"""Unit tests for BitPackEncoder and BitPackDecoder."""

import pytest

from compression.bitPacking import BitPackDecoder, BitPackEncoder


class TestBitPackEncoder:
    def test_encode_empty_sequence(self):
        assert BitPackEncoder.encode_sequence([]) == b""

    def test_encode_empty_gaps(self):
        assert BitPackEncoder.encode_gaps([]) == b""

    def test_encode_negative_raises(self):
        with pytest.raises(ValueError):
            BitPackEncoder.encode_sequence([1, -1, 3])

    def test_encode_overflow_raises(self):
        with pytest.raises(ValueError):
            BitPackEncoder.encode_sequence([0, 0x100000000])

    def test_encode_gaps_decreasing_positions_raises(self):
        with pytest.raises(ValueError):
            BitPackEncoder.encode_gaps([10, 5])


class TestBitPackDecoder:
    def test_decode_empty(self):
        assert BitPackDecoder.decode_sequence(b"") == []
        assert BitPackDecoder.decode_gaps(b"") == []

    def test_decode_short_header_raises(self):
        with pytest.raises(ValueError):
            BitPackDecoder.decode_sequence(b"\x00" * 8)

    def test_decode_truncated_payload_raises(self):
        encoded = BitPackEncoder.encode_sequence([10, 20, 30, 40, 50])
        with pytest.raises(ValueError):
            BitPackDecoder.decode_sequence(encoded[:-1])

    def test_decode_invalid_bit_width_raises(self):
        # min_val=0, bit_width=0, count=3
        bad = (0).to_bytes(4, "little") + bytes([0]) + (3).to_bytes(4, "little")
        with pytest.raises(ValueError):
            BitPackDecoder.decode_sequence(bad)

        # min_val=0, bit_width=33, count=1
        too_wide = (0).to_bytes(4, "little") + bytes([33]) + (1).to_bytes(4, "little") + b"\x00" * 5
        with pytest.raises(ValueError):
            BitPackDecoder.decode_sequence(too_wide)


class TestBitPackRoundTrip:
    def test_roundtrip_singleton(self):
        for value in [0, 1, 42, 0xFFFFFFFF]:
            encoded = BitPackEncoder.encode_sequence([value])
            assert BitPackDecoder.decode_sequence(encoded) == [value]

    def test_roundtrip_identical_values(self):
        values = [1000] * 50
        encoded = BitPackEncoder.encode_sequence(values)
        assert BitPackDecoder.decode_sequence(encoded) == values

    def test_roundtrip_large_ranges(self):
        values = [0, 1, 255, 65535, 1_000_000, 0xFFFFFFFF]
        encoded = BitPackEncoder.encode_sequence(values)
        assert BitPackDecoder.decode_sequence(encoded) == values

    def test_roundtrip_mixed_patterns(self):
        values = [0, 1, 2, 1000, 1002, 1005, 5, 1, 100_000, 3]
        encoded = BitPackEncoder.encode_sequence(values)
        assert BitPackDecoder.decode_sequence(encoded) == values

    def test_roundtrip_gaps(self):
        for positions in [[5], [0, 1, 2, 3], [10, 15, 100, 1000, 1001]]:
            encoded = BitPackEncoder.encode_gaps(positions)
            assert BitPackDecoder.decode_gaps(encoded) == positions
