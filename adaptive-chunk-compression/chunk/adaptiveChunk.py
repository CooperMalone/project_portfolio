from typing import Any, Dict, List, Tuple

from chunk.fixedChunk import FixedChunker


class AdaptiveChunkedCompressor:
    def __init__(self, chunker: FixedChunker, codecs: Dict[str, tuple]):
        """
        codecs = {
            "vbyte": (compress_fn, decompress_fn),
            "bitpack": (...),
            "elias": (...)
        }
        """
        self.chunker = chunker
        self.codecs = codecs

    def _get_size(self, obj: Any) -> int:
        """Normalize size measurement across different formats."""
        if isinstance(obj, (bytes, bytearray)):
            return len(obj)
        if isinstance(obj, list):
            return len(obj) * 4  # assume 4 bytes per int fallback
        try:
            return len(obj)
        except TypeError:
            return 0

    def _choose_best(self, chunk: List[int]) -> Tuple[str, Any]:
        """Try all codecs and return (best_codec_name, compressed_data)."""
        if not self.codecs:
            raise ValueError("No codecs configured")

        best_codec = None
        best_compressed = None
        best_size = float("inf")
        last_error: Exception | None = None

        for name, (compress_fn, _) in self.codecs.items():
            try:
                compressed = compress_fn(chunk)
            except (ValueError, OverflowError, TypeError) as exc:
                last_error = exc
                continue

            size = self._get_size(compressed)
            if size < best_size:
                best_size = size
                best_codec = name
                best_compressed = compressed

        if best_codec is None:
            raise ValueError("All codecs failed to encode chunk") from last_error

        return best_codec, best_compressed

    def choose_codec(self, chunk: List[int]) -> str:
        """Try all codecs and pick smallest."""
        best_codec, _ = self._choose_best(chunk)
        return best_codec

    def compress_list(self, data: List[int]) -> List[Dict[str, Any]]:
        chunks = self.chunker.chunk(data)
        result = []

        for chunk in chunks:
            codec_name, compressed = self._choose_best(chunk)
            result.append({
                "codec": codec_name,
                "data": compressed,
            })

        return result

    def decompress_list(self, compressed_chunks: List[Dict[str, Any]]) -> List[int]:
        result_chunks = []

        for item in compressed_chunks:
            codec_name = item["codec"]
            if codec_name not in self.codecs:
                raise ValueError(f"Unknown codec: {codec_name}")

            _, decompress_fn = self.codecs[codec_name]
            chunk = decompress_fn(item["data"])
            result_chunks.append(chunk)

        return self.chunker.unchunk(result_chunks)


class AdaptiveChunkedPostingList:
    def __init__(self, chunk_size: int, codecs: Dict[str, tuple]):
        self.chunker = FixedChunker(chunk_size)
        self.pipeline = AdaptiveChunkedCompressor(
            self.chunker,
            codecs,
        )

    def compress(self, posting_list: dict) -> dict:
        result = {}

        for term, docs in posting_list.items():
            result[term] = {}

            for doc_id, positions in docs.items():
                result[term][doc_id] = self.pipeline.compress_list(positions)

        return result

    def decompress(self, compressed: dict) -> dict:
        result = {}

        for term, docs in compressed.items():
            result[term] = {}

            for doc_id, chunks in docs.items():
                result[term][doc_id] = self.pipeline.decompress_list(chunks)

        return result
