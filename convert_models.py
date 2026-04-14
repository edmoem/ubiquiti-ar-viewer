"""
Конвертирует все GLB из models/ в BAM (Panda3D) с текстурами.
Декодирует Draco, извлекает WebP текстуры, сохраняет UV-маппинг.

Запуск: python convert_models.py
"""

import io
import json
import os
import struct

import DracoPy
import numpy as np
from PIL import Image
from panda3d.core import (
    Filename,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    InternalName,
    NodePath,
    PNMImage,
    SamplerState,
    StringStream,
    Texture,
    TextureAttrib,
    TextureStage,
    loadPrcFileData,
)

loadPrcFileData("", "window-type none")

MODELS_DIR = "models"


def parse_glb(glb_path: str):
    """Парсит GLB → json, binary data."""
    with open(glb_path, "rb") as f:
        magic = f.read(4)
        if magic != b"glTF":
            return None, None
        f.read(8)  # version + length
        jlen = struct.unpack("<I", f.read(4))[0]
        f.read(4)
        jdata = json.loads(f.read(jlen))
        blen = struct.unpack("<I", f.read(4))[0]
        f.read(4)
        bindata = f.read(blen)
    return jdata, bindata


def extract_texture(jdata: dict, bindata: bytes, slug: str) -> str | None:
    """Извлекает первую текстуру из GLB → PNG файл, возвращает путь."""
    images = jdata.get("images", [])
    if not images:
        return None

    for i, img_info in enumerate(images):
        bv_idx = img_info.get("bufferView")
        if bv_idx is None:
            continue
        bv = jdata["bufferViews"][bv_idx]
        offset = bv.get("byteOffset", 0)
        length = bv["byteLength"]
        img_bytes = bindata[offset : offset + length]

        try:
            img = Image.open(io.BytesIO(img_bytes))
            tex_path = os.path.join(MODELS_DIR, f"{slug}_tex.png")
            img.convert("RGB").save(tex_path)
            return tex_path
        except Exception:
            continue
    return None


def decode_all_meshes(jdata: dict, bindata: bytes):
    """Декодирует все Draco меши → verts, faces, normals, uvs."""
    all_v, all_f, all_n, all_uv = [], [], [], []
    offset = 0

    for mesh in jdata.get("meshes", []):
        for prim in mesh.get("primitives", []):
            draco = prim.get("extensions", {}).get("KHR_draco_mesh_compression")
            if not draco:
                continue
            bv = jdata["bufferViews"][draco["bufferView"]]
            buf = bindata[bv.get("byteOffset", 0) : bv.get("byteOffset", 0) + bv["byteLength"]]
            try:
                decoded = DracoPy.decode(buf)
            except Exception:
                continue

            verts = np.array(decoded.points, dtype=np.float32).reshape(-1, 3)
            faces = np.array(decoded.faces, dtype=np.int32).reshape(-1, 3)

            # Нормали
            normals = None
            try:
                n = np.array(decoded.normals)
                if len(n) > 0:
                    normals = n.reshape(-1, 3).astype(np.float32)
            except Exception:
                pass

            # UV
            uvs = None
            try:
                tc = np.array(decoded.tex_coord)
                if len(tc) > 0:
                    uvs = tc.reshape(-1, 2).astype(np.float32)
            except Exception:
                pass

            all_v.append(verts)
            all_f.append(faces + offset)
            all_n.append(normals if normals is not None else np.zeros_like(verts))
            all_uv.append(uvs if uvs is not None else np.zeros((len(verts), 2), dtype=np.float32))
            offset += len(verts)

    if not all_v:
        return None
    return np.concatenate(all_v), np.concatenate(all_f), np.concatenate(all_n), np.concatenate(all_uv)


def build_bam(verts, faces, normals, uvs, tex_path, out_path):
    """Строит BAM с геометрией + текстурой."""
    has_uv = uvs is not None and not np.allclose(uvs, 0)
    has_tex = tex_path is not None and os.path.exists(tex_path)

    # Формат вершин
    if has_uv:
        fmt = GeomVertexFormat.getV3n3t2()
    else:
        fmt = GeomVertexFormat.getV3n3()

    vdata = GeomVertexData("mesh", fmt, Geom.UHStatic)
    vdata.setNumRows(len(verts))

    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    tw = GeomVertexWriter(vdata, "texcoord") if has_uv else None

    for i in range(len(verts)):
        vw.addData3(float(verts[i][0]), float(verts[i][1]), float(verts[i][2]))
        nw.addData3(float(normals[i][0]), float(normals[i][1]), float(normals[i][2]))
        if tw:
            # Panda3D UV: flip V (1-v)
            tw.addData2(float(uvs[i][0]), 1.0 - float(uvs[i][1]))

    tris = GeomTriangles(Geom.UHStatic)
    for face in faces:
        tris.addVertices(int(face[0]), int(face[1]), int(face[2]))

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    gn = GeomNode("model")
    gn.addGeom(geom)

    node = NodePath(gn)

    # Текстура — встраиваем в BAM
    if has_tex and has_uv:
        img = PNMImage()
        img.read(Filename.fromOsSpecific(os.path.abspath(tex_path)))
        tex = Texture("diffuse")
        tex.load(img)
        tex.setMinfilter(SamplerState.FTLinearMipmapLinear)
        tex.setMagfilter(SamplerState.FTLinear)
        tex.setAnisotropicDegree(4)
        # Пустое имя файла → текстура встроится в BAM
        tex.setFilename(Filename())
        tex.setFullpath(Filename())
        node.setTexture(tex)

    node.writeBamFile(Filename.fromOsSpecific(os.path.abspath(out_path)))


def main():
    glb_files = sorted(f for f in os.listdir(MODELS_DIR) if f.endswith(".glb"))
    print(f"Найдено GLB: {len(glb_files)}\n")

    success = 0
    failed = 0

    for i, glb_file in enumerate(glb_files, 1):
        slug = glb_file.replace(".glb", "")
        glb_path = os.path.join(MODELS_DIR, glb_file)
        bam_path = os.path.join(MODELS_DIR, f"{slug}.bam")

        if os.path.exists(bam_path):
            print(f"  [{i}/{len(glb_files)}] ⏭ {slug}")
            success += 1
            continue

        try:
            jdata, bindata = parse_glb(glb_path)
            if jdata is None:
                print(f"  [{i}/{len(glb_files)}] ✗ {slug} (не glTF)")
                failed += 1
                continue

            result = decode_all_meshes(jdata, bindata)
            if result is None:
                print(f"  [{i}/{len(glb_files)}] ✗ {slug} (нет Draco)")
                failed += 1
                continue

            verts, faces, normals, uvs = result

            # Нормали: пересчитываем если нулевые
            if np.allclose(normals, 0):
                n = np.zeros_like(verts)
                v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
                fn = -np.cross(v1 - v0, v2 - v0)
                fl = np.linalg.norm(fn, axis=1, keepdims=True); fl[fl == 0] = 1
                fn /= fl
                for j in range(3):
                    np.add.at(n, faces[:, j], fn)
                nl = np.linalg.norm(n, axis=1, keepdims=True); nl[nl == 0] = 1
                normals = (n / nl).astype(np.float32)

            # Текстура
            tex_path = extract_texture(jdata, bindata, slug)
            tex_info = f" +tex" if tex_path else ""

            build_bam(verts, faces, normals, uvs, tex_path, bam_path)
            size_kb = os.path.getsize(bam_path) / 1024
            print(f"  [{i}/{len(glb_files)}] ✓ {slug} ({len(verts)} v, {size_kb:.0f}KB{tex_info})")
            success += 1

        except Exception as e:
            print(f"  [{i}/{len(glb_files)}] ✗ {slug}: {e}")
            failed += 1

    print(f"\n=== Готово: {success} ок, {failed} ошибок ===")


if __name__ == "__main__":
    main()
