import os
import re
import struct
import zlib
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from PIL import ExifTags, Image, UnidentifiedImageError

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
JPEG_SOI = b"\xff\xd8"
XMP_APP1_HEADER = b"http://ns.adobe.com/xap/1.0/\x00"
PHOTOSHOP_IRB_HEADER = b"Photoshop 3.0\x00"
MAX_ZLIB_DECOMPRESS_BYTES = 10 * 1024 * 1024

XP_UTF16LE_TAGS = frozenset({
    "XPTitle",
    "XPComment",
    "XPAuthor",
    "XPKeywords",
    "XPSubject",
})

EXTRA_EXIF_TAGS = {
    700: "XMLPacket",
    0x9010: "OffsetTime",
    0x9011: "OffsetTimeOriginal",
    0x9012: "OffsetTimeDigitized",
}

DIGITAL_SOURCE_AI_TOKENS = (
    "trainedalgorithmicmedia",
    "algorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
)

A1111_STRONG_INDICATORS = (
    "negative prompt:",
    "cfg scale:",
    "clip skip:",
    "model hash:",
    "denoising strength:",
)


def _compile_signature_pattern(signature: str) -> re.Pattern[str]:
    """Compiles a case-insensitive boundary-aware pattern for a tool/generator name."""
    return re.compile(
        rf"(?<![a-z0-9]){re.escape(signature.lower())}(?![a-z0-9])",
        re.IGNORECASE,
    )


def _find_matching_signatures(text: str, signatures: List[str]) -> List[str]:
    """Returns distinct signatures from `signatures` that appear as standalone tokens in `text`."""
    if not text:
        return []
    matches: List[str] = []
    for sig in signatures:
        if _compile_signature_pattern(sig).search(text):
            matches.append(sig)
    return matches


def _decompress_zlib_bounded(data: bytes, max_bytes: int = MAX_ZLIB_DECOMPRESS_BYTES) -> bytes:
    """Safely decompresses zlib data with an upper bound to guard against zip bombs."""
    decompressor = zlib.decompressobj()
    output = decompressor.decompress(data, max_bytes)
    if decompressor.unconsumed_tail:
        raise ValueError("Decompressed PNG metadata chunk exceeds maximum allowed size")
    output += decompressor.flush()
    if len(output) > max_bytes:
        raise ValueError("Decompressed PNG metadata chunk exceeds maximum allowed size")
    return output


def _decode_bytes_text(raw: bytes, encoding: str = "utf-8") -> str:
    """Decodes bytes to string, preferring strict UTF-8 with Latin-1 fallback."""
    if encoding == "utf-8":
        try:
            return raw.decode("utf-8").rstrip("\x00")
        except UnicodeDecodeError:
            return raw.decode("latin-1", errors="replace").rstrip("\x00")
    return raw.decode(encoding, errors="replace").rstrip("\x00")


def _decode_user_comment(raw: bytes) -> str:
    """Decodes EXIF UserComment bytes honoring the standard 8-byte charset prefix."""
    if len(raw) < 8:
        return _decode_bytes_text(raw)

    prefix = raw[:8]
    payload = raw[8:]

    if prefix == b"ASCII\x00\x00\x00" or prefix == b"\x00" * 8:
        return _decode_bytes_text(payload)
    if prefix == b"UNICODE\x00":
        if payload.startswith(b"\xff\xfe"):
            return payload[2:].decode("utf-16-le", errors="replace").rstrip("\x00")
        if payload.startswith(b"\xfe\xff"):
            return payload[2:].decode("utf-16-be", errors="replace").rstrip("\x00")
        if len(payload) >= 2 and len(payload) % 2 == 0:
            odd_nulls = sum(1 for i in range(1, len(payload), 2) if payload[i] == 0)
            even_nulls = sum(1 for i in range(0, len(payload), 2) if payload[i] == 0)
            enc = "utf-16-le" if odd_nulls >= even_nulls else "utf-16-be"
            return payload.decode(enc, errors="replace").rstrip("\x00")
        return payload.decode("utf-16", errors="replace").rstrip("\x00")
    if prefix.startswith(b"JIS"):
        return payload.decode("shift_jis", errors="replace").rstrip("\x00")
    return _decode_bytes_text(raw)


def _is_mostly_printable(text: str) -> bool:
    """Checks whether decoded text consists predominantly of printable characters."""
    if not text:
        return True
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\r\n\t")
    return (printable / len(text)) >= 0.85


def _decode_exif_value(tag_name: str, value: Any) -> Any:
    """Normalizes EXIF tag values (bytes, rationals, null-padded strings) for inspection."""
    if isinstance(value, str):
        return value.rstrip("\x00")

    if isinstance(value, bytes):
        if tag_name == "UserComment":
            return _decode_user_comment(value)
        if tag_name in XP_UTF16LE_TAGS:
            return value.decode("utf-16-le", errors="replace").rstrip("\x00")
        if tag_name == "XMLPacket":
            return _decode_bytes_text(value)
        if tag_name in ("ExifVersion", "FlashpixVersion"):
            return value.decode("ascii", errors="replace").rstrip("\x00")

        decoded = _decode_bytes_text(value)
        if len(value) <= 64 or _is_mostly_printable(decoded):
            return decoded
        return f"<binary {len(value)} bytes>"

    if isinstance(value, (int, float)):
        return value

    # Pillow IFDRational or numeric-like objects
    if hasattr(value, "numerator") and hasattr(value, "denominator"):
        if value.denominator == 0:
            return f"{value.numerator}/0"
        return round(float(value), 6)

    if isinstance(value, (tuple, list)):
        converted = [_decode_exif_value(tag_name, item) for item in value]
        return tuple(converted) if isinstance(value, tuple) else converted

    return str(value)


def _parse_utc_offset(offset_str: Optional[str]) -> Optional[timezone]:
    """Parses EXIF/ISO timezone offset strings like '+05:30', '-0400', or 'Z'."""
    if not offset_str:
        return None
    cleaned = offset_str.strip()
    if cleaned.upper() == "Z":
        return timezone.utc
    match = re.fullmatch(r"([+-])(\d{2}):?(\d{2})", cleaned)
    if not match:
        return None
    sign = 1 if match.group(1) == "+" else -1
    hours = int(match.group(2))
    minutes = int(match.group(3))
    if hours > 23 or minutes > 59:
        return None
    return timezone(sign * timedelta(hours=hours, minutes=minutes))


def _parse_metadata_timestamp(
    ts_value: Any, offset_value: Optional[Any] = None
) -> Tuple[Optional[datetime], bool]:
    """
    Parses EXIF or ISO 8601 timestamp strings into a datetime object.

    Returns:
        (parsed_datetime_or_None, is_invalid_format)
    """
    if ts_value is None:
        return None, False

    raw = str(ts_value).strip().rstrip("\x00").strip()
    if not raw:
        return None, False

    # Common EXIF zero/blank placeholders
    if re.fullmatch(r"[0:\-\sT]+", raw) and "0000" in raw:
        return None, True
    if raw.startswith("    :"):
        return None, True

    # Try ISO 8601 first if 'T' or date dashes with offset appear
    iso_candidate = raw
    if len(iso_candidate) >= 10 and iso_candidate[4] == ":" and iso_candidate[7] == ":":
        # Convert EXIF YYYY:MM:DD prefix to YYYY-MM-DD
        iso_candidate = f"{iso_candidate[:4]}-{iso_candidate[5:7]}-{iso_candidate[8:]}"

    # Strip fractional subseconds if non-standard or parse with fromisoformat
    if iso_candidate.endswith("Z"):
        iso_candidate = iso_candidate[:-1] + "+00:00"

    parsed: Optional[datetime] = None
    try:
        parsed = datetime.fromisoformat(iso_candidate)
    except ValueError:
        for fmt in (
            "%Y:%m:%d %H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
            "%Y:%m:%d %H:%M:%S.%f",
            "%Y-%m-%d %H:%M:%S.%f",
            "%Y:%m:%d",
            "%Y-%m-%d",
        ):
            try:
                parsed = datetime.strptime(raw, fmt)
                break
            except ValueError:
                continue

    if parsed is None:
        return None, True

    if parsed.tzinfo is None and offset_value is not None:
        tz = _parse_utc_offset(str(offset_value))
        if tz is not None:
            parsed = parsed.replace(tzinfo=tz)

    return parsed, False


class DocumentMetadataForensics:
    """
    Forensic analysis engine for detecting AI generation and digital tampering
    in uploaded insurance claim images and documents.

    Inspects EXIF metadata tags, software signatures (e.g., Midjourney, DALL-E, Photoshop),
    and missing camera sensor fingerprints typical of synthetic imagery.
    """

    KNOWN_AI_GENERATORS = [
        "stable diffusion",
        "midjourney",
        "dall-e",
        "dall·e",
        "novelai",
        "adobe firefly",
        "bing image creator",
        "flux.1",
        "comfyui",
        "automatic1111",
        "invokeai",
        "fooocus",
        "ideogram",
        "leonardo.ai",
        "imagen",
        "made with google ai",
        "recraft",
        "krea",
        "chatgpt",
        "gpt-4o",
    ]

    KNOWN_MANIPULATION_SOFTWARE = [
        "photoshop",
        "gimp",
        "canva",
        "lightroom",
        "pixelmator",
        "affinity photo",
        "snapseed",
        "picsart",
        "facetune",
    ]

    def __init__(self):
        pass

    def extract_exif(self, image_path: str) -> Dict[str, Any]:
        """Extracts human-readable EXIF metadata dictionary from an image file."""
        path_str = os.fspath(image_path)
        if not os.path.exists(path_str):
            raise FileNotFoundError(f"Image not found at {path_str}")

        try:
            with Image.open(path_str) as img:
                exif_obj = img.getexif()
                if not exif_obj:
                    return {}

                decoded_exif: Dict[str, Any] = {}

                def _ingest_ifd(items: Any, tag_lookup: Dict[int, str]) -> None:
                    for tag_id, value in items:
                        tag_name = tag_lookup.get(
                            tag_id, EXTRA_EXIF_TAGS.get(tag_id, str(tag_id))
                        )
                        decoded_val = _decode_exif_value(tag_name, value)
                        if tag_name not in decoded_exif:
                            decoded_exif[tag_name] = decoded_val

                _ingest_ifd(exif_obj.items(), ExifTags.TAGS)

                for ifd_id, lookup in (
                    (ExifTags.IFD.Exif, ExifTags.TAGS),
                    (ExifTags.IFD.GPSInfo, ExifTags.GPSTAGS),
                    (ExifTags.IFD.Interop, ExifTags.TAGS),
                ):
                    try:
                        sub_ifd = exif_obj.get_ifd(ifd_id)
                        if sub_ifd:
                            _ingest_ifd(sub_ifd.items(), lookup)
                    except (KeyError, ValueError, TypeError):
                        continue

                return decoded_exif
        except Exception as e:
            return {"error": str(e)}

    def _parse_png_structure(self, image_path: str) -> Dict[str, Any]:
        """
        Parses raw PNG binary chunks (tEXt, zTXt, iTXt), verifying chunk bounds and CRC32.
        """
        result: Dict[str, Any] = {
            "is_png": False,
            "text_chunks": {},
            "xmp_packets": [],
            "errors": [],
        }

        try:
            with open(image_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                file_size = f.tell()
                f.seek(0)

                sig = f.read(8)
                if sig != PNG_SIGNATURE:
                    return result

                result["is_png"] = True
                seen_ihdr = False
                seen_iend = False

                while f.tell() < file_size:
                    header = f.read(8)
                    if len(header) < 8:
                        result["errors"].append("Truncated PNG chunk header")
                        break

                    length, chunk_type = struct.unpack(">I4s", header)
                    if length > 0x7FFFFFFF:
                        result["errors"].append("Invalid PNG chunk length exceeding 2GB limit")
                        break

                    remaining = file_size - f.tell()
                    if length + 4 > remaining:
                        chunk_name = chunk_type.decode("ascii", errors="replace")
                        result["errors"].append(f"Truncated PNG chunk '{chunk_name}'")
                        break

                    data = f.read(length)
                    crc_bytes = f.read(4)
                    expected_crc = struct.unpack(">I", crc_bytes)[0]
                    actual_crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF

                    chunk_name = chunk_type.decode("ascii", errors="replace")
                    if actual_crc != expected_crc:
                        result["errors"].append(
                            f"PNG CRC32 mismatch in chunk '{chunk_name}'"
                        )

                    if chunk_type == b"IHDR":
                        seen_ihdr = True
                    elif chunk_type == b"tEXt":
                        self._ingest_png_text_chunk(data, result)
                    elif chunk_type == b"zTXt":
                        self._ingest_png_ztxt_chunk(data, result)
                    elif chunk_type == b"iTXt":
                        self._ingest_png_itxt_chunk(data, result)
                    elif chunk_type == b"IEND":
                        seen_iend = True
                        break

                if not seen_ihdr:
                    result["errors"].append("Missing PNG IHDR chunk")
                if not seen_iend:
                    result["errors"].append("Missing PNG IEND chunk (truncated file)")
        except OSError as exc:
            result["errors"].append(f"I/O error reading PNG: {exc}")

        return result

    @staticmethod
    def _record_png_chunk(result: Dict[str, Any], keyword: str, text: str) -> None:
        if not keyword:
            return
        chunks = result["text_chunks"]
        if keyword in chunks:
            if text and text not in chunks[keyword]:
                chunks[keyword] = f"{chunks[keyword]}\n{text}"
        else:
            chunks[keyword] = text
        if keyword.lower() == "xml:com.adobe.xmp" and text:
            result["xmp_packets"].append(text)

    def _ingest_png_text_chunk(self, data: bytes, result: Dict[str, Any]) -> None:
        if b"\x00" not in data:
            result["errors"].append("Malformed PNG tEXt chunk missing null separator")
            return
        keyword_b, text_b = data.split(b"\x00", 1)
        keyword = keyword_b.decode("latin-1", errors="replace").strip()
        text = _decode_bytes_text(text_b)
        self._record_png_chunk(result, keyword, text)

    def _ingest_png_ztxt_chunk(self, data: bytes, result: Dict[str, Any]) -> None:
        if b"\x00" not in data:
            result["errors"].append("Malformed PNG zTXt chunk missing null separator")
            return
        keyword_b, rest = data.split(b"\x00", 1)
        if not rest:
            result["errors"].append("Malformed PNG zTXt chunk missing compression method")
            return
        compression_method = rest[0]
        if compression_method != 0:
            result["errors"].append(
                f"Unsupported PNG zTXt compression method: {compression_method}"
            )
            return
        try:
            raw_text = _decompress_zlib_bounded(rest[1:])
        except (zlib.error, ValueError) as exc:
            result["errors"].append(f"Failed to decompress PNG zTXt chunk: {exc}")
            return

        keyword = keyword_b.decode("latin-1", errors="replace").strip()
        text = _decode_bytes_text(raw_text)
        self._record_png_chunk(result, keyword, text)

    def _ingest_png_itxt_chunk(self, data: bytes, result: Dict[str, Any]) -> None:
        if b"\x00" not in data:
            result["errors"].append("Malformed PNG iTXt chunk missing keyword separator")
            return
        keyword_b, rest = data.split(b"\x00", 1)
        if len(rest) < 2:
            result["errors"].append("Malformed PNG iTXt chunk header")
            return

        compression_flag = rest[0]
        compression_method = rest[1]
        parts = rest[2:].split(b"\x00", 2)
        if len(parts) != 3:
            result["errors"].append("Malformed PNG iTXt chunk fields")
            return

        _, _, text_bytes = parts
        if compression_flag == 1:
            if compression_method != 0:
                result["errors"].append(
                    f"Unsupported PNG iTXt compression method: {compression_method}"
                )
                return
            try:
                text_bytes = _decompress_zlib_bounded(text_bytes)
            except (zlib.error, ValueError) as exc:
                result["errors"].append(f"Failed to decompress PNG iTXt chunk: {exc}")
                return
        elif compression_flag != 0:
            result["errors"].append(
                f"Invalid PNG iTXt compression flag: {compression_flag}"
            )
            return

        keyword = keyword_b.decode("latin-1", errors="replace").strip()
        text = text_bytes.decode("utf-8", errors="replace").rstrip("\x00")
        self._record_png_chunk(result, keyword, text)

    def extract_png_text_chunks(self, image_path: str) -> Dict[str, str]:
        """
        Extracts PNG metadata chunks (tEXt/zTXt/iTXt) commonly embedded by AI image generation UIs
        (e.g., Automatic1111, ComfyUI, InvokeAI) which store prompts and sampler configs.
        """
        path_str = os.fspath(image_path)
        if not os.path.exists(path_str):
            raise FileNotFoundError(f"Image not found at {path_str}")
        parsed = self._parse_png_structure(path_str)
        return parsed["text_chunks"]

    def _parse_jpeg_structure(self, image_path: str) -> Dict[str, Any]:
        """
        Scans JPEG segments for COM comments, APP1 XMP packets, APP13 Photoshop IRB,
        APP11 JUMBF/C2PA markers, and segment truncation errors.
        """
        result: Dict[str, Any] = {
            "is_jpeg": False,
            "comments": [],
            "xmp_packets": [],
            "photoshop_irb_present": False,
            "c2pa_present": False,
            "errors": [],
        }

        try:
            with open(image_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                file_size = f.tell()
                f.seek(0)

                if f.read(2) != JPEG_SOI:
                    return result
                result["is_jpeg"] = True

                while f.tell() < file_size:
                    byte = f.read(1)
                    if not byte:
                        break
                    if byte != b"\xff":
                        result["errors"].append("Malformed JPEG marker alignment")
                        break

                    # Skip fill 0xFF padding bytes
                    marker_byte = f.read(1)
                    while marker_byte == b"\xff":
                        marker_byte = f.read(1)
                    if not marker_byte:
                        result["errors"].append("Truncated JPEG marker")
                        break

                    marker = marker_byte[0]
                    if marker == 0x00 or marker == 0x01 or (0xD0 <= marker <= 0xD8):
                        continue
                    if marker == 0xD9:  # EOI
                        break

                    len_bytes = f.read(2)
                    if len(len_bytes) < 2:
                        result["errors"].append("Truncated JPEG segment length")
                        break
                    seg_len = struct.unpack(">H", len_bytes)[0]
                    if seg_len < 2 or f.tell() + (seg_len - 2) > file_size:
                        result["errors"].append(f"Truncated JPEG segment 0xFF{marker:02X}")
                        break

                    payload = f.read(seg_len - 2)

                    if marker == 0xFE:  # COM
                        comment = _decode_bytes_text(payload).strip()
                        if comment:
                            result["comments"].append(comment)
                    elif marker == 0xE1:  # APP1
                        if payload.startswith(XMP_APP1_HEADER):
                            xml_text = _decode_bytes_text(payload[len(XMP_APP1_HEADER):])
                            if xml_text:
                                result["xmp_packets"].append(xml_text)
                    elif marker == 0xED:  # APP13
                        if payload.startswith(PHOTOSHOP_IRB_HEADER):
                            result["photoshop_irb_present"] = True
                    elif marker == 0xEB:  # APP11 (JUMBF / C2PA)
                        if b"jumb" in payload[:16] or b"c2pa" in payload[:64].lower():
                            result["c2pa_present"] = True
                    elif marker == 0xDA:  # SOS: image scan data follows until EOI
                        break
        except OSError as exc:
            result["errors"].append(f"I/O error reading JPEG: {exc}")

        return result

    @staticmethod
    def _parse_xmp_packets(xmp_packets: List[str]) -> Dict[str, Any]:
        """Extracts key forensic attributes and elements from XMP XML packets."""
        if not xmp_packets:
            return {}

        target_fields = {
            "creatortool": "CreatorTool",
            "softwareagent": "SoftwareAgent",
            "software": "Software",
            "make": "Make",
            "model": "Model",
            "description": "Description",
            "creator": "Creator",
            "credit": "Credit",
            "digitalsourcetype": "DigitalSourceType",
            "createdate": "CreateDate",
            "modifydate": "ModifyDate",
            "metadatadate": "MetadataDate",
            "action": "HistoryAction",
        }

        extracted: Dict[str, Any] = {}

        def _add_value(canonical: str, val: str) -> None:
            cleaned = val.strip()
            if not cleaned:
                return
            if canonical not in extracted:
                extracted[canonical] = cleaned
            elif isinstance(extracted[canonical], list):
                if cleaned not in extracted[canonical]:
                    extracted[canonical].append(cleaned)
            elif extracted[canonical] != cleaned:
                extracted[canonical] = [extracted[canonical], cleaned]

        for packet in xmp_packets:
            # Strip XMP packet wrapper if present
            xml_start = packet.find("<")
            xml_end = packet.rfind(">")
            if xml_start == -1 or xml_end <= xml_start:
                continue
            xml_body = packet[xml_start : xml_end + 1]

            try:
                root = ET.fromstring(xml_body)
            except ET.ParseError:
                continue

            for elem in root.iter():
                for attr_name, attr_val in elem.attrib.items():
                    local_attr = attr_name.split("}")[-1].split(":")[-1].lower()
                    if local_attr in target_fields:
                        _add_value(target_fields[local_attr], attr_val)

                local_tag = elem.tag.split("}")[-1].split(":")[-1].lower()
                if local_tag in target_fields:
                    if elem.text and elem.text.strip():
                        _add_value(target_fields[local_tag], elem.text)
                    else:
                        # Handle RDF containers (<rdf:Alt><rdf:li>...</rdf:li></rdf:Alt>)
                        for sub in elem.iter():
                            sub_local = sub.tag.split("}")[-1].lower()
                            if sub_local == "li" and sub.text and sub.text.strip():
                                _add_value(target_fields[local_tag], sub.text)

        return extracted

    @staticmethod
    def _validate_image_file(image_path: str) -> Tuple[str, Optional[str]]:
        """Validates that the file is a decodable, non-truncated image and returns its format."""
        try:
            if os.path.getsize(image_path) == 0:
                return "UNKNOWN", "Empty file (0 bytes)"
        except OSError as exc:
            return "UNKNOWN", str(exc)

        detected_format = "UNKNOWN"
        try:
            with Image.open(image_path) as img:
                detected_format = img.format or "UNKNOWN"
                img.verify()
            with Image.open(image_path) as img:
                img.load()
            return detected_format, None
        except (
            UnidentifiedImageError,
            OSError,
            SyntaxError,
            ValueError,
            Image.DecompressionBombError,
        ) as exc:
            return detected_format, str(exc)

    @staticmethod
    def _has_ai_png_chunks(png_chunks: Dict[str, str]) -> bool:
        """Detects Stable Diffusion / ComfyUI / NovelAI generation parameters in PNG text."""
        if not png_chunks:
            return False

        lower_keys = {k.lower(): v for k, v in png_chunks.items()}
        if any(k in lower_keys for k in ("prompt", "workflow", "sd-metadata")):
            return True

        combined = " ".join(f"{k}: {v}" for k, v in png_chunks.items()).lower()
        if any(ind in combined for ind in A1111_STRONG_INDICATORS):
            return True

        if "steps:" in combined and ("sampler:" in combined or "seed:" in combined):
            return True

        if "parameters" in lower_keys and any(
            token in lower_keys["parameters"].lower()
            for token in ("steps:", "sampler:", "seed:", "negative prompt:", "cfg scale:")
        ):
            return True

        return False

    @staticmethod
    def _evaluate_timestamps(
        exif: Dict[str, Any], xmp: Dict[str, Any]
    ) -> List[Tuple[str, float]]:
        """Evaluates capture/modification timestamps for invalid, future, or paradoxical dates."""
        findings: List[Tuple[str, float]] = []
        now_utc = datetime.now(timezone.utc)

        orig_raw = exif.get("DateTimeOriginal") or xmp.get("CreateDate")
        mod_raw = exif.get("DateTime") or xmp.get("ModifyDate")
        dig_raw = exif.get("DateTimeDigitized")

        orig_dt, orig_invalid = _parse_metadata_timestamp(
            orig_raw, exif.get("OffsetTimeOriginal")
        )
        mod_dt, mod_invalid = _parse_metadata_timestamp(
            mod_raw, exif.get("OffsetTime")
        )
        dig_dt, dig_invalid = _parse_metadata_timestamp(
            dig_raw, exif.get("OffsetTimeDigitized")
        )

        if orig_invalid or mod_invalid or dig_invalid:
            findings.append((
                "INVALID_METADATA_TIMESTAMP: Unparseable or placeholder timestamp detected in metadata.",
                0.25,
            ))

        # Check future timestamps with timezone-aware vs naive clock skew tolerance
        future_flagged = False
        for label, dt in (
            ("DateTimeOriginal", orig_dt),
            ("DateTime", mod_dt),
            ("DateTimeDigitized", dig_dt),
        ):
            if dt is None:
                continue
            if dt.tzinfo is not None:
                if dt.astimezone(timezone.utc) > now_utc + timedelta(hours=2):
                    future_flagged = True
            else:
                if dt.replace(tzinfo=timezone.utc) > now_utc + timedelta(hours=26):
                    future_flagged = True
            if future_flagged:
                findings.append((
                    f"FUTURE_METADATA_TIMESTAMP: {label} ({dt.isoformat()}) is in the future.",
                    0.35,
                ))
                break

        # Compare capture vs modification timestamps when both parse cleanly
        if orig_dt is not None and mod_dt is not None:
            if (orig_dt.tzinfo is None) == (mod_dt.tzinfo is None):
                delta_seconds = (mod_dt - orig_dt).total_seconds()
                if delta_seconds < -60:
                    findings.append((
                        f"METADATA_TIMESTAMP_PARADOX: Modification date ({mod_raw}) precedes capture date ({orig_raw}).",
                        0.35,
                    ))
                elif delta_seconds > 60:
                    findings.append((
                        f"METADATA_TIMESTAMP_DIVERGENCE: Capture date ({orig_raw}) differs from file modification date ({mod_raw}).",
                        0.20,
                    ))

        return findings

    def analyze_authenticity(self, image_path: str) -> Dict[str, Any]:
        """
        Executes forensic heuristics against image metadata (EXIF, PNG chunks, JPEG markers, and XMP).

        Returns:
            Dict containing suspicion score, flagged anomalies, and evidence breakdown.
        """
        path_str = os.fspath(image_path)
        if not os.path.exists(path_str):
            raise FileNotFoundError(f"Image not found at {path_str}")

        detected_format, validation_error = self._validate_image_file(path_str)
        exif = self.extract_exif(path_str)
        png_parsed = self._parse_png_structure(path_str)
        jpeg_parsed = self._parse_jpeg_structure(path_str)

        png_chunks: Dict[str, str] = png_parsed["text_chunks"]
        xmp_packets: List[str] = []
        xmp_packets.extend(png_parsed["xmp_packets"])
        xmp_packets.extend(jpeg_parsed["xmp_packets"])
        if isinstance(exif.get("XMLPacket"), str):
            xmp_packets.append(exif["XMLPacket"])
        xmp_data = self._parse_xmp_packets(xmp_packets)

        flags: List[str] = []
        breakdown: List[Dict[str, Any]] = []
        suspicion_score = 0.0

        def _add_flag(flag_message: str, weight: float) -> None:
            nonlocal suspicion_score
            flags.append(flag_message)
            suspicion_score += weight
            breakdown.append({"flag": flag_message, "weight": weight})

        # Heuristic 0: File integrity / structural corruption
        structural_errors = png_parsed["errors"] + jpeg_parsed["errors"]
        is_corrupt = validation_error is not None or bool(structural_errors)
        if is_corrupt:
            detail = validation_error or "; ".join(structural_errors)
            _add_flag(
                f"CORRUPT_OR_INVALID_IMAGE: Image failed structural or decode validation ({detail}).",
                0.80,
            )

        # Heuristic 1: Inspect PNG Generation chunks (Automatic1111 / ComfyUI / NovelAI)
        if self._has_ai_png_chunks(png_chunks):
            _add_flag(
                "AI_SYNTHESIS_CHUNK_DETECTED: Found AI generation parameters/workflow in PNG text chunks.",
                0.95,
            )

        # Heuristic 2: IPTC/XMP DigitalSourceType AI provenance
        digital_source = str(xmp_data.get("DigitalSourceType", "")).lower()
        if any(tok in digital_source for tok in DIGITAL_SOURCE_AI_TOKENS):
            _add_flag(
                f"AI_PROVENANCE_TAG_DETECTED: DigitalSourceType indicates synthetic media ({xmp_data.get('DigitalSourceType')}).",
                0.95,
            )

        # Heuristic 3: Inspect unified metadata text across EXIF, PNG chunks, JPEG COM, and XMP
        exif_valid = bool(exif) and "error" not in exif
        exif_text_fields = (
            "Software",
            "ProcessingSoftware",
            "HostComputer",
            "UserComment",
            "ImageDescription",
            "Artist",
            "Copyright",
            "Make",
            "Model",
            "XPComment",
            "XPAuthor",
            "XPTitle",
            "XPSubject",
        )
        text_corpus_parts: List[str] = []
        if exif_valid:
            text_corpus_parts.extend(str(exif.get(k, "")) for k in exif_text_fields if exif.get(k))
        if png_chunks:
            text_corpus_parts.extend(f"{k} {v}" for k, v in png_chunks.items())
        if jpeg_parsed["comments"]:
            text_corpus_parts.extend(jpeg_parsed["comments"])
        if xmp_data:
            text_corpus_parts.extend(str(v) for v in xmp_data.values())

        combined_text = " ".join(text_corpus_parts)

        ai_matches = _find_matching_signatures(combined_text, self.KNOWN_AI_GENERATORS)
        if ai_matches:
            _add_flag(
                f"AI_GENERATION_SIGNATURE_DETECTED: Found '{', '.join(ai_matches)}' in metadata fields.",
                0.90,
            )

        edit_matches = _find_matching_signatures(
            combined_text, self.KNOWN_MANIPULATION_SOFTWARE
        )
        if not edit_matches and jpeg_parsed["photoshop_irb_present"]:
            edit_matches = ["photoshop (APP13 IRB)"]
        if edit_matches:
            _add_flag(
                f"IMAGE_EDITING_SOFTWARE_DETECTED: Found '{', '.join(edit_matches)}' in metadata.",
                0.40,
            )

        # Heuristic 4: Missing metadata & physical camera hardware checks
        has_any_metadata = exif_valid or bool(xmp_data)
        make_val = (exif.get("Make") if exif_valid else None) or xmp_data.get("Make")
        model_val = (exif.get("Model") if exif_valid else None) or xmp_data.get("Model")
        has_camera_hardware = bool(make_val and model_val)

        if not has_any_metadata:
            if not is_corrupt and suspicion_score < 0.85:
                _add_flag(
                    "STRIPPED_OR_MISSING_METADATA: Authentic camera photos normally contain camera make/model tags.",
                    0.35,
                )
        else:
            if not has_camera_hardware and suspicion_score < 0.80:
                _add_flag(
                    "NO_HARDWARE_SIGNATURE: Missing camera Make and Model tags.",
                    0.25,
                )

            # Heuristic 5: Temporal consistency & future/paradox timestamp checks
            for ts_flag, ts_weight in self._evaluate_timestamps(
                exif if exif_valid else {}, xmp_data
            ):
                _add_flag(ts_flag, ts_weight)

        normalized_score = min(max(round(suspicion_score, 2), 0.0), 1.0)

        return {
            "image_path": os.path.basename(path_str),
            "image_format": detected_format,
            "suspicion_score": normalized_score,
            "verdict": (
                "FLAGGED_FOR_MANUAL_REVIEW"
                if normalized_score >= 0.5
                else "LIKELY_AUTHENTIC"
            ),
            "flags": flags,
            "score_breakdown": breakdown,
            "raw_metadata": exif,
            "png_chunks_found": list(png_chunks.keys()),
            "xmp_metadata": xmp_data,
            "jpeg_comments": jpeg_parsed["comments"],
        }
