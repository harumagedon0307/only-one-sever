import json
import struct
from typing import Any, Dict, Tuple


GLB_MAGIC = 0x46546C67
GLB_VERSION = 2
JSON_CHUNK_TYPE = 0x4E4F534A
BIN_CHUNK_TYPE = 0x004E4942
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class GLBTextureError(Exception):
    pass


def _parse_glb(glb_bytes: bytes) -> Tuple[Dict[str, Any], bytes]:
    if len(glb_bytes) < 12:
        raise GLBTextureError("GLB header is too short.")

    magic, version, total_length = struct.unpack_from("<III", glb_bytes, 0)
    if magic != GLB_MAGIC:
        raise GLBTextureError("Invalid GLB magic header.")
    if version != GLB_VERSION:
        raise GLBTextureError(f"Unsupported GLB version: {version}")
    if total_length > len(glb_bytes):
        raise GLBTextureError("GLB file appears truncated.")
    if total_length < 20:
        raise GLBTextureError("GLB file is too short.")

    offset = 12
    json_chunk = None
    bin_chunk = b""
    payload = glb_bytes[:total_length]

    while offset + 8 <= total_length:
        chunk_length, chunk_type = struct.unpack_from("<II", payload, offset)
        offset += 8
        chunk = payload[offset : offset + chunk_length]
        offset += chunk_length

        if len(chunk) != chunk_length:
            raise GLBTextureError("Invalid GLB chunk length.")

        if chunk_type == JSON_CHUNK_TYPE and json_chunk is None:
            json_chunk = chunk
        elif chunk_type == BIN_CHUNK_TYPE and bin_chunk == b"":
            bin_chunk = chunk

    if offset != total_length:
        raise GLBTextureError("GLB chunk layout is invalid.")

    if json_chunk is None:
        raise GLBTextureError("GLB JSON chunk is missing.")

    try:
        gltf = json.loads(json_chunk.decode("utf-8"))
    except Exception as exc:
        raise GLBTextureError("Failed to parse GLB JSON chunk.") from exc

    return gltf, bin_chunk


def _build_glb(gltf: Dict[str, Any], bin_chunk: bytes) -> bytes:
    json_bytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    json_padding = (4 - (len(json_bytes) % 4)) % 4
    json_chunk = json_bytes + (b" " * json_padding)

    bin_padding = (4 - (len(bin_chunk) % 4)) % 4
    padded_bin = bin_chunk + (b"\x00" * bin_padding)

    total_length = 12 + 8 + len(json_chunk) + 8 + len(padded_bin)

    header = struct.pack("<III", GLB_MAGIC, GLB_VERSION, total_length)
    json_header = struct.pack("<II", len(json_chunk), JSON_CHUNK_TYPE)
    bin_header = struct.pack("<II", len(padded_bin), BIN_CHUNK_TYPE)

    return header + json_header + json_chunk + bin_header + padded_bin


def _append_binary(bin_chunk: bytes, payload: bytes) -> Tuple[bytes, int, int]:
    mutable = bytearray(bin_chunk)
    while len(mutable) % 4 != 0:
        mutable.append(0)

    byte_offset = len(mutable)
    mutable.extend(payload)
    byte_length = len(payload)

    while len(mutable) % 4 != 0:
        mutable.append(0)

    return bytes(mutable), byte_offset, byte_length


def _ensure_single_buffer(gltf: Dict[str, Any]) -> None:
    buffers = gltf.get("buffers", [])
    if len(buffers) > 1:
        raise GLBTextureError("Only single-buffer GLB files are supported.")


def _set_texture_on_materials(gltf: Dict[str, Any], texture_index: int) -> None:
    materials = gltf.setdefault("materials", [])
    if not materials:
        materials.append(
            {
                "name": "AppliedTextureMaterial",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": texture_index}
                },
            }
        )

        for mesh in gltf.get("meshes", []):
            for primitive in mesh.get("primitives", []):
                primitive["material"] = 0
        return

    for material in materials:
        pbr = material.setdefault("pbrMetallicRoughness", {})
        pbr["baseColorTexture"] = {"index": texture_index}


def _ensure_uv_coordinates(gltf: Dict[str, Any]) -> None:
    for mesh in gltf.get("meshes", []):
        for primitive in mesh.get("primitives", []):
            attrs = primitive.get("attributes", {})
            if "TEXCOORD_0" in attrs:
                return
    raise GLBTextureError(
        "Model has no TEXCOORD_0. Texture mapping cannot be applied."
    )


def apply_png_texture_to_glb(glb_bytes: bytes, png_bytes: bytes) -> bytes:
    if not png_bytes:
        raise GLBTextureError("Texture file is empty.")
    if not png_bytes.startswith(PNG_SIGNATURE):
        raise GLBTextureError("Texture file is not a PNG.")

    gltf, bin_chunk = _parse_glb(glb_bytes)
    _ensure_single_buffer(gltf)
    _ensure_uv_coordinates(gltf)

    updated_bin, img_offset, img_length = _append_binary(bin_chunk, png_bytes)

    buffers = gltf.setdefault("buffers", [])
    if not buffers:
        buffers.append({"byteLength": 0})

    buffers[0]["byteLength"] = len(updated_bin)
    buffers[0].pop("uri", None)

    buffer_views = gltf.setdefault("bufferViews", [])
    new_buffer_view_index = len(buffer_views)
    buffer_views.append(
        {
            "buffer": 0,
            "byteOffset": img_offset,
            "byteLength": img_length,
        }
    )

    images = gltf.setdefault("images", [])
    new_image_index = len(images)
    images.append(
        {
            "bufferView": new_buffer_view_index,
            "mimeType": "image/png",
            "name": "uploaded_texture",
        }
    )

    textures = gltf.setdefault("textures", [])
    new_texture_index = len(textures)
    textures.append({"source": new_image_index})

    _set_texture_on_materials(gltf, new_texture_index)

    return _build_glb(gltf, updated_bin)
