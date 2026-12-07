import io
import json
import struct
import sys
import zlib
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Tuple

import pytest
from PIL import ExifTags, Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "code"))

from metadata_forensics import DocumentMetadataForensics, PNG_SIGNATURE  # noqa: E402


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _inject_png_chunks(png_bytes: bytes, extra_chunks: Iterable[Tuple[bytes, bytes]]) -> bytes:
    assert png_bytes.startswith(PNG_SIGNATURE)
    pos = len(PNG_SIGNATURE)
    ihdr_len = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
    ihdr_end = pos + 12 + ihdr_len
    injected = b"".join(_png_chunk(ctype, cdata) for ctype, cdata in extra_chunks)
    return png_bytes[:ihdr_end] + injected + png_bytes[ihdr_end:]


def _make_base_png_bytes(size: Tuple[int, int] = (16, 16), **save_kwargs) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(40, 100, 180)).save(buf, format="PNG", **save_kwargs)
    return buf.getvalue()


def _make_base_jpeg_bytes(size: Tuple[int, int] = (16, 16), **save_kwargs) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(120, 80, 60)).save(buf, format="JPEG", **save_kwargs)
    return buf.getvalue()


def _inject_jpeg_segments(jpeg_bytes: bytes, segments: Iterable[Tuple[int, bytes]]) -> bytes:
    assert jpeg_bytes.startswith(b"\xff\xd8")
    encoded = bytearray()
    for marker, payload in segments:
        encoded.extend(struct.pack(">BBH", 0xFF, marker, len(payload) + 2))
        encoded.extend(payload)
    return jpeg_bytes[:2] + bytes(encoded) + jpeg_bytes[2:]


@pytest.fixture
def engine() -> DocumentMetadataForensics:
    return DocumentMetadataForensics()


class TestAuthenticImages:
    def test_authentic_camera_jpeg_with_sub_ifds(self, engine, tmp_path: Path):
        exif = Image.Exif()
        exif[0x010F] = "Canon"
        exif[0x0110] = "EOS R5"
        exif[0x0131] = "Firmware 1.8.1"
        exif[0x0132] = "2024:05:10 14:30:01"  # 1-second normal camera write delay
        exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
        exif_ifd[0x9003] = "2024:05:10 14:30:00"
        exif_ifd[0x9286] = b"ASCII\x00\x00\x00Shot on location"

        img_path = tmp_path / "authentic_canon.jpg"
        img_path.write_bytes(_make_base_jpeg_bytes(exif=exif.tobytes()))

        result = engine.analyze_authenticity(str(img_path))
        assert result["verdict"] == "LIKELY_AUTHENTIC"
        assert result["suspicion_score"] == 0.0
        assert result["flags"] == []
        assert result["image_format"] == "JPEG"
        assert result["raw_metadata"]["Make"] == "Canon"
        assert result["raw_metadata"]["Model"] == "EOS R5"
        assert result["raw_metadata"]["DateTimeOriginal"] == "2024:05:10 14:30:00"
        assert result["raw_metadata"]["UserComment"] == "Shot on location"

    def test_timezone_offset_timestamps_do_not_false_positive(self, engine, tmp_path: Path):
        exif = Image.Exif()
        exif[0x010F] = "Sony"
        exif[0x0110] = "ILCE-7M4"
        exif[0x0132] = "2024:06:15 09:00:00"
        exif[0x9010] = "+00:00"  # OffsetTime
        exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
        exif_ifd[0x9003] = "2024:06:15 14:30:00"
        exif_ifd[0x9011] = "+05:30"  # OffsetTimeOriginal (same instant!)

        img_path = tmp_path / "tz_match.jpg"
        img_path.write_bytes(_make_base_jpeg_bytes(exif=exif.tobytes()))

        result = engine.analyze_authenticity(str(img_path))
        assert result["verdict"] == "LIKELY_AUTHENTIC"
        assert result["suspicion_score"] == 0.0
        assert result["flags"] == []

    def test_authentic_tiff_with_exif(self, engine, tmp_path: Path):
        exif = Image.Exif()
        exif[0x010F] = "Nikon"
        exif[0x0110] = "Z8"
        exif[0x0132] = "2024:03:01 10:00:00"
        exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
        exif_ifd[0x9003] = "2024:03:01 10:00:00"

        img_path = tmp_path / "authentic.tiff"
        Image.new("RGB", (16, 16), color=(10, 20, 30)).save(
            img_path, format="TIFF", exif=exif.tobytes()
        )

        result = engine.analyze_authenticity(str(img_path))
        assert result["image_format"] == "TIFF"
        assert result["verdict"] == "LIKELY_AUTHENTIC"
        assert result["suspicion_score"] == 0.0
        assert result["raw_metadata"]["Make"] == "Nikon"
        assert result["raw_metadata"]["Model"] == "Z8"

    def test_authentic_png_with_exif_and_no_non_text_chunk_pollution(self, engine, tmp_path: Path):
        exif = Image.Exif()
        exif[0x010F] = "Apple"
        exif[0x0110] = "iPhone 15 Pro"
        exif[0x0132] = "2024:04:10 12:00:00"
        exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
        exif_ifd[0x9003] = "2024:04:10 12:00:00"

        img_path = tmp_path / "authentic_png.png"
        img_path.write_bytes(
            _make_base_png_bytes(exif=exif.tobytes(), dpi=(72, 72))
        )

        result = engine.analyze_authenticity(str(img_path))
        assert result["image_format"] == "PNG"
        assert result["verdict"] == "LIKELY_AUTHENTIC"
        assert result["suspicion_score"] == 0.0
        assert result["png_chunks_found"] == []
        assert result["raw_metadata"]["Make"] == "Apple"

    def test_word_boundary_prevents_substring_false_positives(self, engine, tmp_path: Path):
        exif = Image.Exif()
        exif[0x010F] = "InfluxCam"
        exif[0x0110] = "Sensor-X"
        exif[0x0131] = "HTML5 Canvas Firmware"
        exif[0x0132] = "2024:01:01 08:00:00"
        exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
        exif_ifd[0x9003] = "2024:01:01 08:00:00"

        img_path = tmp_path / "boundary.jpg"
        img_path.write_bytes(_make_base_jpeg_bytes(exif=exif.tobytes()))

        result = engine.analyze_authenticity(str(img_path))
        assert result["verdict"] == "LIKELY_AUTHENTIC"
        assert result["suspicion_score"] == 0.0


class TestPngChunkParsing:
    def test_a1111_text_chunk_detected(self, engine, tmp_path: Path):
        params = (
            "damaged car bumper, insurance photo\n"
            "Negative prompt: blurry, cartoon\n"
            "Steps: 28, Sampler: Euler a, CFG scale: 7, Seed: 987654321"
        )
        png_bytes = _inject_png_chunks(
            _make_base_png_bytes(),
            [(b"tEXt", b"parameters\x00" + params.encode("latin-1"))],
        )
        img_path = tmp_path / "a1111.png"
        img_path.write_bytes(png_bytes)

        result = engine.analyze_authenticity(str(img_path))
        assert result["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"
        assert result["suspicion_score"] >= 0.95
        assert "parameters" in result["png_chunks_found"]
        assert any("AI_SYNTHESIS_CHUNK_DETECTED" in f for f in result["flags"])

    def test_comfyui_prompt_and_workflow_chunks_case_insensitive(self, engine, tmp_path: Path):
        prompt_json = json.dumps({"1": {"class_type": "KSampler", "inputs": {"seed": 42}}})
        png_bytes = _inject_png_chunks(
            _make_base_png_bytes(),
            [(b"tEXt", b"Prompt\x00" + prompt_json.encode("utf-8"))],
        )
        img_path = tmp_path / "comfy.png"
        img_path.write_bytes(png_bytes)

        result = engine.analyze_authenticity(str(img_path))
        assert result["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"
        assert result["suspicion_score"] >= 0.95
        assert "Prompt" in result["png_chunks_found"]

    def test_ztxt_compressed_chunk_decompressed_and_flagged(self, engine, tmp_path: Path):
        payload = b"Steps: 30, Sampler: DPM++ 2M Karras, CFG scale: 6.5, Seed: 112233"
        ztxt_data = b"parameters\x00\x00" + zlib.compress(payload)
        png_bytes = _inject_png_chunks(_make_base_png_bytes(), [(b"zTXt", ztxt_data)])
        img_path = tmp_path / "ztxt_ai.png"
        img_path.write_bytes(png_bytes)

        chunks = engine.extract_png_text_chunks(str(img_path))
        assert "parameters" in chunks
        assert "DPM++ 2M Karras" in chunks["parameters"]

        result = engine.analyze_authenticity(str(img_path))
        assert result["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"
        assert result["suspicion_score"] >= 0.95

    def test_itxt_uncompressed_with_empty_lang_and_translated_keyword(self, engine, tmp_path: Path):
        # Empty language_tag and empty translated_keyword produce consecutive null bytes
        # right after compression_flag=0, compression_method=0.
        utf8_text = "Generated by Midjourney v6 — claim photo © 2025".encode("utf-8")
        itxt_data = b"Description\x00\x00\x00\x00\x00" + utf8_text
        png_bytes = _inject_png_chunks(_make_base_png_bytes(), [(b"iTXt", itxt_data)])
        img_path = tmp_path / "itxt_uncompressed.png"
        img_path.write_bytes(png_bytes)

        chunks = engine.extract_png_text_chunks(str(img_path))
        assert chunks["Description"] == "Generated by Midjourney v6 — claim photo © 2025"

        result = engine.analyze_authenticity(str(img_path))
        assert result["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"
        assert any("AI_GENERATION_SIGNATURE_DETECTED" in f for f in result["flags"])

    def test_itxt_compressed_utf8_and_xmp_chunk(self, engine, tmp_path: Path):
        xmp_xml = (
            '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            '<rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
            'xmp:CreatorTool="Adobe Firefly 3.0"/>'
            "</rdf:RDF></x:xmpmeta>"
        ).encode("utf-8")
        itxt_data = b"XML:com.adobe.xmp\x00\x01\x00en\x00XMP\x00" + zlib.compress(xmp_xml)
        png_bytes = _inject_png_chunks(_make_base_png_bytes(), [(b"iTXt", itxt_data)])
        img_path = tmp_path / "itxt_xmp.png"
        img_path.write_bytes(png_bytes)

        result = engine.analyze_authenticity(str(img_path))
        assert result["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"
        assert result["xmp_metadata"]["CreatorTool"] == "Adobe Firefly 3.0"
        assert any("AI_GENERATION_SIGNATURE_DETECTED" in f for f in result["flags"])

    def test_duplicate_png_chunk_keywords_preserved(self, engine, tmp_path: Path):
        png_bytes = _inject_png_chunks(
            _make_base_png_bytes(),
            [
                (b"tEXt", b"Comment\x00First note"),
                (b"tEXt", b"Comment\x00Created with DALL-E"),
            ],
        )
        img_path = tmp_path / "dup_chunks.png"
        img_path.write_bytes(png_bytes)

        chunks = engine.extract_png_text_chunks(str(img_path))
        assert "First note" in chunks["Comment"]
        assert "DALL-E" in chunks["Comment"]

        result = engine.analyze_authenticity(str(img_path))
        assert result["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"

    def test_png_crc_mismatch_and_corrupt_ztxt_flagged_without_crash(self, engine, tmp_path: Path):
        bad_ztxt = _png_chunk(b"zTXt", b"parameters\x00\x00not_valid_zlib")
        # Corrupt the CRC on a tEXt chunk
        good_text = bytearray(_png_chunk(b"tEXt", b"Title\x00Claim"))
        good_text[-1] ^= 0xFF

        base = _make_base_png_bytes()
        pos = len(PNG_SIGNATURE)
        ihdr_len = struct.unpack(">I", base[pos : pos + 4])[0]
        ihdr_end = pos + 12 + ihdr_len
        corrupt_png = base[:ihdr_end] + bytes(good_text) + bad_ztxt + base[ihdr_end:]

        img_path = tmp_path / "corrupt_crc.png"
        img_path.write_bytes(corrupt_png)

        result = engine.analyze_authenticity(str(img_path))
        assert result["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"
        assert any("CORRUPT_OR_INVALID_IMAGE" in f for f in result["flags"])

    def test_bogus_huge_png_chunk_length_does_not_oom(self, engine, tmp_path: Path):
        bogus_chunk = struct.pack(">I4s", 0x7FFFFFF0, b"tEXt") + b"abc"
        base = _make_base_png_bytes()
        img_path = tmp_path / "bogus_len.png"
        img_path.write_bytes(base[:33] + bogus_chunk + base[33:])

        chunks = engine.extract_png_text_chunks(str(img_path))
        assert chunks == {}
        result = engine.analyze_authenticity(str(img_path))
        assert result["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"
        assert any("CORRUPT_OR_INVALID_IMAGE" in f for f in result["flags"])

    def test_extract_png_chunks_on_jpeg_returns_empty(self, engine, tmp_path: Path):
        img_path = tmp_path / "plain.jpg"
        img_path.write_bytes(_make_base_jpeg_bytes())
        assert engine.extract_png_text_chunks(str(img_path)) == {}


class TestExifAndJpegAndXmpForensics:
    def test_exif_user_comment_utf16le_detected(self, engine, tmp_path: Path):
        exif = Image.Exif()
        exif[0x010F] = "Generic"
        exif[0x0110] = "Cam"
        exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
        exif_ifd[0x9286] = b"UNICODE\x00" + "Generated by Midjourney".encode("utf-16-le")

        img_path = tmp_path / "utf16_comment.jpg"
        img_path.write_bytes(_make_base_jpeg_bytes(exif=exif.tobytes()))

        result = engine.analyze_authenticity(str(img_path))
        assert result["raw_metadata"]["UserComment"] == "Generated by Midjourney"
        assert result["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"
        assert any("AI_GENERATION_SIGNATURE_DETECTED" in f for f in result["flags"])

    def test_windows_xp_comment_utf16le_detected(self, engine, tmp_path: Path):
        exif = Image.Exif()
        exif[0x9C9C] = "Created with DALL-E 3".encode("utf-16-le") + b"\x00\x00"

        img_path = tmp_path / "xp_comment.jpg"
        img_path.write_bytes(_make_base_jpeg_bytes(exif=exif.tobytes()))

        result = engine.analyze_authenticity(str(img_path))
        assert "DALL-E 3" in result["raw_metadata"]["XPComment"]
        assert result["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"

    def test_jpeg_com_marker_detected(self, engine, tmp_path: Path):
        jpeg_bytes = _inject_jpeg_segments(
            _make_base_jpeg_bytes(),
            [(0xFE, b"Synthesized using Stable Diffusion XL")],
        )
        img_path = tmp_path / "com_ai.jpg"
        img_path.write_bytes(jpeg_bytes)

        result = engine.analyze_authenticity(str(img_path))
        assert result["jpeg_comments"] == ["Synthesized using Stable Diffusion XL"]
        assert result["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"
        assert any("AI_GENERATION_SIGNATURE_DETECTED" in f for f in result["flags"])

    def test_jpeg_xmp_digital_source_type_and_creator_tool(self, engine, tmp_path: Path):
        xmp_payload = (
            b"http://ns.adobe.com/xap/1.0/\x00"
            b'<x:xmpmeta xmlns:x="adobe:ns:meta/">'
            b'<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
            b'<rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" '
            b'xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
            b'xmp:CreatorTool="Canva" '
            b'Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/>'
            b"</rdf:RDF></x:xmpmeta>"
        )
        jpeg_bytes = _inject_jpeg_segments(_make_base_jpeg_bytes(), [(0xE1, xmp_payload)])
        img_path = tmp_path / "xmp_iptc.jpg"
        img_path.write_bytes(jpeg_bytes)

        result = engine.analyze_authenticity(str(img_path))
        assert result["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"
        assert result["suspicion_score"] == 1.0
        assert result["xmp_metadata"]["CreatorTool"] == "Canva"
        assert any("AI_PROVENANCE_TAG_DETECTED" in f for f in result["flags"])
        assert any("IMAGE_EDITING_SOFTWARE_DETECTED" in f for f in result["flags"])

    def test_jpeg_app13_photoshop_irb_flagged(self, engine, tmp_path: Path):
        jpeg_bytes = _inject_jpeg_segments(
            _make_base_jpeg_bytes(),
            [(0xED, b"Photoshop 3.0\x008BIM\x04\x04\x00\x00\x00\x00")],
        )
        img_path = tmp_path / "app13_ps.jpg"
        img_path.write_bytes(jpeg_bytes)

        result = engine.analyze_authenticity(str(img_path))
        assert result["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"
        assert any("IMAGE_EDITING_SOFTWARE_DETECTED" in f for f in result["flags"])

    def test_stripped_exif_jpeg_flagged_with_missing_metadata(self, engine, tmp_path: Path):
        img_path = tmp_path / "stripped.jpg"
        img_path.write_bytes(_make_base_jpeg_bytes())

        result = engine.analyze_authenticity(str(img_path))
        assert result["suspicion_score"] == 0.35
        assert result["verdict"] == "LIKELY_AUTHENTIC"
        assert any("STRIPPED_OR_MISSING_METADATA" in f for f in result["flags"])


class TestTimestampForensics:
    def test_future_timestamp_flagged(self, engine, tmp_path: Path):
        future_dt = (datetime.now(timezone.utc) + timedelta(days=365)).strftime(
            "%Y:%m:%d %H:%M:%S"
        )
        exif = Image.Exif()
        exif[0x010F] = "Canon"
        exif[0x0110] = "EOS R6"
        exif[0x0132] = future_dt
        exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
        exif_ifd[0x9003] = future_dt

        img_path = tmp_path / "future.jpg"
        img_path.write_bytes(_make_base_jpeg_bytes(exif=exif.tobytes()))

        result = engine.analyze_authenticity(str(img_path))
        assert any("FUTURE_METADATA_TIMESTAMP" in f for f in result["flags"])
        assert result["suspicion_score"] >= 0.35

    def test_modification_before_capture_paradox_flagged(self, engine, tmp_path: Path):
        exif = Image.Exif()
        exif[0x010F] = "Canon"
        exif[0x0110] = "EOS R6"
        exif[0x0132] = "2024:05:10 10:00:00"
        exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
        exif_ifd[0x9003] = "2024:05:10 12:00:00"

        img_path = tmp_path / "paradox.jpg"
        img_path.write_bytes(_make_base_jpeg_bytes(exif=exif.tobytes()))

        result = engine.analyze_authenticity(str(img_path))
        assert any("METADATA_TIMESTAMP_PARADOX" in f for f in result["flags"])

    def test_significant_timestamp_divergence_flagged(self, engine, tmp_path: Path):
        exif = Image.Exif()
        exif[0x010F] = "Nikon"
        exif[0x0110] = "D850"
        exif[0x0131] = "Adobe Photoshop CC"
        exif[0x0132] = "2024:05:12 18:00:00"
        exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
        exif_ifd[0x9003] = "2024:05:10 12:00:00"

        img_path = tmp_path / "diverged.jpg"
        img_path.write_bytes(_make_base_jpeg_bytes(exif=exif.tobytes()))

        result = engine.analyze_authenticity(str(img_path))
        assert result["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"
        assert any("METADATA_TIMESTAMP_DIVERGENCE" in f for f in result["flags"])
        assert any("IMAGE_EDITING_SOFTWARE_DETECTED" in f for f in result["flags"])

    def test_invalid_placeholder_timestamp_flagged(self, engine, tmp_path: Path):
        exif = Image.Exif()
        exif[0x010F] = "Canon"
        exif[0x0110] = "EOS R6"
        exif[0x0132] = "0000:00:00 00:00:00"

        img_path = tmp_path / "invalid_ts.jpg"
        img_path.write_bytes(_make_base_jpeg_bytes(exif=exif.tobytes()))

        result = engine.analyze_authenticity(str(img_path))
        assert any("INVALID_METADATA_TIMESTAMP" in f for f in result["flags"])


class TestErrorAndEdgeCases:
    def test_missing_file_raises_file_not_found(self, engine, tmp_path: Path):
        missing = str(tmp_path / "does_not_exist.png")
        with pytest.raises(FileNotFoundError):
            engine.extract_exif(missing)
        with pytest.raises(FileNotFoundError):
            engine.extract_png_text_chunks(missing)
        with pytest.raises(FileNotFoundError):
            engine.analyze_authenticity(missing)

    def test_empty_and_non_image_files_are_flagged_not_authentic(self, engine, tmp_path: Path):
        empty_path = tmp_path / "empty.jpg"
        empty_path.write_bytes(b"")
        res_empty = engine.analyze_authenticity(str(empty_path))
        assert res_empty["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"
        assert any("CORRUPT_OR_INVALID_IMAGE" in f for f in res_empty["flags"])

        text_path = tmp_path / "fake.jpg"
        text_path.write_text("definitely not an image", encoding="utf-8")
        res_text = engine.analyze_authenticity(str(text_path))
        assert res_text["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"
        assert any("CORRUPT_OR_INVALID_IMAGE" in f for f in res_text["flags"])

    def test_truncated_jpeg_flagged_as_corrupt(self, engine, tmp_path: Path):
        jpeg_bytes = _make_base_jpeg_bytes(size=(64, 64))
        trunc_path = tmp_path / "truncated.jpg"
        trunc_path.write_bytes(jpeg_bytes[:-25])

        result = engine.analyze_authenticity(str(trunc_path))
        assert result["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"
        assert any("CORRUPT_OR_INVALID_IMAGE" in f for f in result["flags"])

    def test_truncated_ai_png_retains_prompt_evidence_and_clamps_score(self, engine, tmp_path: Path):
        png_bytes = _inject_png_chunks(
            _make_base_png_bytes(size=(64, 64)),
            [(b"tEXt", b"parameters\x00Steps: 20, Sampler: Euler, Seed: 777")],
        )
        trunc_path = tmp_path / "trunc_ai.png"
        trunc_path.write_bytes(png_bytes[:-20])

        result = engine.analyze_authenticity(trunc_path)
        assert result["verdict"] == "FLAGGED_FOR_MANUAL_REVIEW"
        assert result["suspicion_score"] == 1.0
        assert any("CORRUPT_OR_INVALID_IMAGE" in f for f in result["flags"])
        assert any("AI_SYNTHESIS_CHUNK_DETECTED" in f for f in result["flags"])
        assert "score_breakdown" in result
        assert len(result["score_breakdown"]) == len(result["flags"])
