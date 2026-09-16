import os
from typing import Dict, Any, List, Optional
from PIL import Image, ExifTags


class DocumentMetadataForensics:
    """
    Forensic analysis engine for detecting AI generation and digital tampering
    in uploaded insurance claim images and documents.
    
    Inspects EXIF metadata tags, software signatures (e.g., Midjourney, DALL-E, Photoshop),
    and missing camera sensor fingerprints typical of synthetic imagery.
    """

    KNOWN_AI_GENERATORS = [
        "stable diffusion", "midjourney", "dall-e", "novelai", 
        "adobe firefly", "bing image creator", "flux.1", "comfyui"
    ]

    KNOWN_MANIPULATION_SOFTWARE = [
        "photoshop", "gimp", "canva", "lightroom", "pixelmator"
    ]

    def __init__(self):
        pass

    def extract_exif(self, image_path: str) -> Dict[str, Any]:
        """Extracts human-readable EXIF metadata dictionary from an image file."""
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found at {image_path}")

        try:
            with Image.open(image_path) as img:
                exif_data = img._getexif()
                if not exif_data:
                    return {}

                decoded_exif = {}
                for tag_id, value in exif_data.items():
                    tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    # Handle raw binary / non-string items safely
                    if isinstance(value, (str, int, float)):
                        decoded_exif[tag_name] = value
                    else:
                        decoded_exif[tag_name] = str(value)

                return decoded_exif
        except Exception as e:
            return {"error": str(e)}

    def extract_png_text_chunks(self, image_path: str) -> Dict[str, str]:
        """
        Extracts PNG metadata chunks (tEXt/iTXt) commonly embedded by AI image generation UIs
        (e.g., Automatic1111, ComfyUI, InvokeAI) which store prompts and sampler configs in img.info.
        """
        try:
            with Image.open(image_path) as img:
                info_dict = {}
                for k, v in img.info.items():
                    if isinstance(v, (str, int, float)):
                        info_dict[str(k)] = str(v)
                    elif isinstance(v, bytes):
                        try:
                            info_dict[str(k)] = v.decode("utf-8", errors="ignore")
                        except Exception:
                            pass
                return info_dict
        except Exception:
            return {}

    def analyze_authenticity(self, image_path: str) -> Dict[str, Any]:
        """
        Executes forensic heuristics against image metadata (EXIF and PNG chunks).
        
        Returns:
            Dict containing suspicion score, flagged anomalies, and evidence breakdown.
        """
        exif = self.extract_exif(image_path)
        png_chunks = self.extract_png_text_chunks(image_path)
        flags: List[str] = []
        suspicion_score = 0.0

        # Heuristic 1: Inspect PNG Generation chunks (Automatic1111 / ComfyUI / NovelAI)
        combined_chunks = " ".join(f"{k}: {v}" for k, v in png_chunks.items()).lower()
        sd_indicators = ["negative prompt:", "steps:", "sampler:", "cfg scale:", "seed:", "clip skip:", "model hash:"]
        if any(ind in combined_chunks for ind in sd_indicators) or "prompt" in png_chunks or "workflow" in png_chunks:
            flags.append("AI_SYNTHESIS_CHUNK_DETECTED: Found AI generation parameters/workflow in PNG text chunks.")
            suspicion_score += 0.95

        # Heuristic 2: Complete absence of EXIF metadata in a supposed camera photo
        if not exif or "error" in exif:
            if suspicion_score < 0.9:
                flags.append("STRIPPED_OR_MISSING_METADATA: Authentic camera photos normally contain camera make/model tags.")
                suspicion_score += 0.35
        else:
            # Check software signature tags
            software = str(exif.get("Software", "")).lower()
            user_comment = str(exif.get("UserComment", "")).lower()
            image_description = str(exif.get("ImageDescription", "")).lower()

            combined_text = f"{software} {user_comment} {image_description}"

            for ai_sig in self.KNOWN_AI_GENERATORS:
                if ai_sig in combined_text:
                    flags.append(f"AI_GENERATION_SIGNATURE_DETECTED: Found '{ai_sig}' in metadata fields.")
                    suspicion_score += 0.90

            for tool in self.KNOWN_MANIPULATION_SOFTWARE:
                if tool in combined_text:
                    flags.append(f"IMAGE_EDITING_SOFTWARE_DETECTED: Found '{tool}' in Software tag.")
                    suspicion_score += 0.40

            # Heuristic 3: Check for presence of essential physical camera metadata
            has_camera_hardware = "Make" in exif and "Model" in exif
            if not has_camera_hardware and suspicion_score < 0.8:
                flags.append("NO_HARDWARE_SIGNATURE: Missing camera Make and Model tags.")
                suspicion_score += 0.25

            # Heuristic 4: Temporal inconsistency between capture and modification timestamps
            orig_time = exif.get("DateTimeOriginal")
            mod_time = exif.get("DateTime")
            if orig_time and mod_time and str(orig_time) != str(mod_time):
                flags.append(f"METADATA_TIMESTAMP_DIVERGENCE: Capture date ({orig_time}) differs from file modification date ({mod_time}).")
                suspicion_score += 0.20

        normalized_score = min(round(suspicion_score, 2), 1.0)

        return {
            "image_path": os.path.basename(image_path),
            "suspicion_score": normalized_score,
            "verdict": "FLAGGED_FOR_MANUAL_REVIEW" if normalized_score >= 0.5 else "LIKELY_AUTHENTIC",
            "flags": flags,
            "raw_metadata": exif,
            "png_chunks_found": list(png_chunks.keys())
        }

