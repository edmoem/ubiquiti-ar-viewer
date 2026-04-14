"""
Парсер 3D моделей Ubiquiti — скачивает все GLB с store.ui.com

Запуск: python scrape_ubiquiti.py
Результат: папка models/ с GLB файлами + catalog.json
"""

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request, urlopen

CATEGORIES = [
    "all-wifi",
    "all-switching",
    "all-cloud-gateways",
    "all-cameras-nvrs",
    "all-door-access",
    "all-integrations",
]

BASE = "https://store.ui.com"
HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
OUT_DIR = "models"
GLB_RE = re.compile(r'https://cdn\.ecomm\.ui\.com/products/([a-f0-9-]+)/([a-f0-9-]+)\.glb')
NAME_RE = re.compile(r'"name"\s*:\s*"([^"]+)"')
PRODUCT_RE = re.compile(r'/us/en/category/[a-z0-9-]+/products/[a-zA-Z0-9_-]+')


def fetch(url: str) -> str:
    req = Request(url, headers=HEADERS)
    with urlopen(req, timeout=15) as r:
        return r.read().decode("utf-8", errors="replace")


def download(url: str, path: str) -> None:
    req = Request(url, headers=HEADERS)
    with urlopen(req, timeout=30) as r, open(path, "wb") as f:
        while True:
            chunk = r.read(65536)
            if not chunk:
                break
            f.write(chunk)


def get_all_products() -> list[str]:
    """Собираем все product URLs из всех категорий."""
    products = set()
    for cat in CATEGORIES:
        print(f"  Категория: {cat}...", end=" ", flush=True)
        try:
            html = fetch(f"{BASE}/us/en/category/{cat}")
            found = PRODUCT_RE.findall(html)
            products.update(found)
            print(f"{len(found)} продуктов")
        except Exception as e:
            print(f"ОШИБКА: {e}")
    return sorted(products)


def check_product(url: str) -> dict | None:
    """Проверяет один продукт — есть ли GLB."""
    slug = url.rsplit("/", 1)[-1]
    try:
        html = fetch(f"{BASE}{url}")
        glb_match = GLB_RE.search(html)
        name_match = NAME_RE.search(html)
        if glb_match:
            return {
                "slug": slug,
                "name": name_match.group(1) if name_match else slug,
                "product_id": glb_match.group(1),
                "model_id": glb_match.group(2),
                "glb_url": glb_match.group(0),
                "page_url": f"{BASE}{url}",
            }
    except Exception:
        pass
    return None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Собираем продукты
    print("=== Собираю продукты ===")
    products = get_all_products()
    print(f"\nВсего: {len(products)} продуктов\n")

    # 2. Проверяем GLB параллельно (10 потоков)
    print("=== Ищу 3D модели ===")
    catalog = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(check_product, url): url for url in products}
        done = 0
        for future in as_completed(futures):
            done += 1
            result = future.result()
            slug = futures[future].rsplit("/", 1)[-1]
            if result:
                catalog.append(result)
                print(f"  [{done}/{len(products)}] ✓ {result['name']}")
            else:
                print(f"  [{done}/{len(products)}] ✗ {slug}")

    print(f"\nС 3D моделями: {len(catalog)} из {len(products)}\n")

    # 3. Скачиваем GLB параллельно
    print("=== Скачиваю GLB модели ===")
    def download_one(item):
        path = os.path.join(OUT_DIR, f"{item['slug']}.glb")
        if os.path.exists(path):
            return item["slug"], "уже есть"
        try:
            download(item["glb_url"], path)
            size_mb = os.path.getsize(path) / 1024 / 1024
            return item["slug"], f"{size_mb:.1f} MB"
        except Exception as e:
            return item["slug"], f"ОШИБКА: {e}"

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {pool.submit(download_one, item): item for item in catalog}
        for future in as_completed(futures):
            slug, status = future.result()
            print(f"  {slug}: {status}")

    # 4. Сохраняем каталог
    catalog_path = os.path.join(OUT_DIR, "catalog.json")
    with open(catalog_path, "w") as f:
        json.dump(catalog, f, indent=2, ensure_ascii=False)

    print(f"\n=== Готово ===")
    print(f"Каталог: {catalog_path}")
    print(f"Моделей: {len(catalog)}")
    print(f"Папка: {OUT_DIR}/")

    # Итого
    total_size = sum(
        os.path.getsize(os.path.join(OUT_DIR, f"{item['slug']}.glb"))
        for item in catalog
        if os.path.exists(os.path.join(OUT_DIR, f"{item['slug']}.glb"))
    )
    print(f"Размер: {total_size / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
