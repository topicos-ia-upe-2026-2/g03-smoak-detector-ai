"""Audita o D-Fire e gera artefatos reproduzíveis para YOLOv7.

Nenhuma imagem ou anotação de origem é modificada. A auditoria falha quando
encontra estrutura incompleta, rótulos inválidos, duplicatas ou divergências
das listas oficiais fornecidas.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, UnidentifiedImageError

SUFFIXES = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")
BOUNDARY_EPSILON = 1e-9
EXAMPLE_COLORS = {0: "#f59e0b", 1: "#ef4444"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _category(classes: set[int], class_names: tuple[str, str]) -> str:
    if classes == {0, 1}:
        return "ambos"
    if classes:
        return class_names[next(iter(classes))]
    return "nenhum"


def inspect(root: Path, class_names: tuple[str, str]):
    records: list[dict[str, object]] = []
    errors: list[str] = []
    hashes: dict[str, list[tuple[str, str]]] = defaultdict(list)
    ids: dict[str, list[str]] = defaultdict(list)

    for split in SPLITS:
        images_dir = root / split / "images"
        labels_dir = root / split / "labels"
        if not images_dir.is_dir() or not labels_dir.is_dir():
            errors.append(f"{split}: esperado images/ e labels/ em {root / split}")
            continue

        images = sorted(path for path in images_dir.rglob("*") if path.suffix.lower() in SUFFIXES)
        if not images:
            errors.append(f"{split}: nenhuma imagem encontrada")
        seen_labels: set[Path] = set()

        for image in images:
            relative = image.relative_to(images_dir)
            label = labels_dir / relative.with_suffix(".txt")
            key = f"{split}/{relative.as_posix()}"
            classes: set[int] = set()
            boxes: Counter[int] = Counter()

            try:
                with Image.open(image) as opened:
                    opened.verify()
                with Image.open(image) as opened:
                    width, height = opened.size
                if width < 1 or height < 1:
                    raise ValueError("dimensões inválidas")
                image_hash = sha256(image)
                hashes[image_hash].append((split, key))
                ids[image.stem.casefold()].append(key)
            except (OSError, UnidentifiedImageError, ValueError) as exc:
                errors.append(f"{key}: imagem inválida: {exc}")
                continue

            if not label.is_file():
                errors.append(f"{key}: rótulo ausente (use .txt vazio para imagem negativa)")
                continue
            seen_labels.add(label.resolve())

            for line_number, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
                if not line.strip():
                    continue
                parts = line.split()
                try:
                    if len(parts) != 5:
                        raise ValueError("cada caixa exige classe x y w h")
                    cls = int(parts[0])
                    if str(cls) != parts[0] or cls not in (0, 1):
                        raise ValueError("classe deve ser 0 ou 1")
                    x, y, w, h = map(float, parts[1:])
                    if not (0 < w <= 1 and 0 < h <= 1 and 0 <= x <= 1 and 0 <= y <= 1):
                        raise ValueError("coordenadas fora do intervalo YOLO")
                    if not (
                        -BOUNDARY_EPSILON <= x - w / 2
                        and x + w / 2 <= 1 + BOUNDARY_EPSILON
                        and -BOUNDARY_EPSILON <= y - h / 2
                        and y + h / 2 <= 1 + BOUNDARY_EPSILON
                    ):
                        raise ValueError("caixa ultrapassa a imagem")
                    classes.add(cls)
                    boxes[cls] += 1
                except (ValueError, OverflowError) as exc:
                    errors.append(f"{key}:{line_number}: {exc}")

            records.append(
                {
                    "split": split,
                    "image": key,
                    "image_id": image.stem,
                    "sha256": image_hash,
                    "width": width,
                    "height": height,
                    "category": _category(classes, class_names),
                    "boxes_0": boxes[0],
                    "boxes_1": boxes[1],
                }
            )

        for label in labels_dir.rglob("*.txt"):
            if label.resolve() not in seen_labels:
                errors.append(f"{split}: rótulo sem imagem correspondente: {label}")

    duplicate_groups = []
    for digest, occurrences in hashes.items():
        if len(occurrences) > 1:
            group = {
                "sha256": digest,
                "cross_split": len({split for split, _ in occurrences}) > 1,
                "images": [key for _, key in occurrences],
            }
            duplicate_groups.append(group)
            kind = "entre partições" if group["cross_split"] else "na mesma partição"
            errors.append(f"duplicata {kind} SHA-256 {digest}: " + ", ".join(group["images"]))

    repeated_ids = {image_id: keys for image_id, keys in ids.items() if len(keys) > 1}
    for image_id, keys in repeated_ids.items():
        errors.append(f"ID repetido {image_id}: " + ", ".join(keys))

    return records, errors, duplicate_groups, repeated_ids


def _read_official_ids(path: Path) -> set[str]:
    identifiers = set()
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        token = line.split()[0].replace("\\", "/")
        identifiers.add(Path(token).stem.casefold())
    return identifiers


def compare_official_splits(records: list[dict[str, object]], official_dir: Path):
    comparison = {}
    errors = []
    for split in SPLITS:
        source = official_dir / f"{split}.txt"
        if not source.is_file():
            errors.append(f"lista oficial ausente: {source}")
            continue
        official = _read_official_ids(source)
        observed = {
            str(record["image_id"]).casefold()
            for record in records
            if record["split"] == split
        }
        missing = sorted(official - observed)
        extra = sorted(observed - official)
        comparison[split] = {
            "official_count": len(official),
            "observed_count": len(observed),
            "missing_count": len(missing),
            "extra_count": len(extra),
            "missing_ids": missing,
            "extra_ids": extra,
        }
        if missing or extra:
            errors.append(
                f"{split}: divergência da lista oficial "
                f"({len(missing)} ausentes, {len(extra)} extras)"
            )
    return comparison, errors


def _draw_example(root: Path, record: dict[str, object], target: Path) -> None:
    split = str(record["split"])
    relative = Path(str(record["image"])).relative_to(split)
    image_path = root / split / "images" / relative
    label_path = root / split / "labels" / relative.with_suffix(".txt")
    with Image.open(image_path) as opened:
        image = opened.convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        cls_raw, x_raw, y_raw, w_raw, h_raw = line.split()
        cls = int(cls_raw)
        x, y, box_width, box_height = map(float, (x_raw, y_raw, w_raw, h_raw))
        x1 = int((x - box_width / 2) * width)
        y1 = int((y - box_height / 2) * height)
        x2 = int((x + box_width / 2) * width)
        y2 = int((y + box_height / 2) * height)
        draw.rectangle((x1, y1, x2, y2), outline=EXAMPLE_COLORS[cls], width=4)
        draw.text((x1 + 4, max(0, y1 - 14)), "fumaca" if cls == 0 else "fogo", fill=EXAMPLE_COLORS[cls])
    target.parent.mkdir(parents=True, exist_ok=True)
    image.thumbnail((1280, 1280))
    image.save(target, quality=90)


def render_examples(
    root: Path,
    records: list[dict[str, object]],
    output: Path,
    per_category: int,
) -> list[str]:
    created = []
    counters: Counter[str] = Counter()
    for record in records:
        if record["split"] != "train":
            continue
        category = str(record["category"])
        if counters[category] >= per_category:
            continue
        counters[category] += 1
        target = output / "examples" / f"{category}_{counters[category]:02d}.jpg"
        _draw_example(root, record, target)
        created.append(str(target))
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/data_audit"))
    parser.add_argument("--class-zero", choices=("fumaça", "fogo"), required=True)
    parser.add_argument("--class-one", choices=("fumaça", "fogo"), required=True)
    parser.add_argument(
        "--official-splits",
        type=Path,
        help="Pasta opcional com train.txt, val.txt e test.txt oficiais.",
    )
    parser.add_argument("--examples-per-category", type=int, default=2)
    args = parser.parse_args()
    if args.class_zero == args.class_one:
        parser.error("As classes 0 e 1 devem ser diferentes")
    if args.examples_per_category < 0:
        parser.error("--examples-per-category não pode ser negativo")

    root = args.root.resolve()
    class_names = (args.class_zero, args.class_one)
    records, errors, duplicate_groups, repeated_ids = inspect(root, class_names)
    official_comparison = None
    if args.official_splits:
        official_comparison, official_errors = compare_official_splits(
            records, args.official_splits.resolve()
        )
        errors.extend(official_errors)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        "split",
        "image",
        "image_id",
        "sha256",
        "width",
        "height",
        "category",
        "boxes_0",
        "boxes_1",
    )
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    # Só renderiza após a integridade dos rótulos ser confirmada; assim um
    # rótulo malformado continua aparecendo no summary.json em vez de esconder
    # o diagnóstico com uma segunda exceção durante o desenho.
    examples = (
        render_examples(root, records, output, args.examples_per_category)
        if not errors
        else []
    )
    summary = {
        "source": str(root),
        "class_names": list(class_names),
        "counts": {
            split: dict(Counter(row["category"] for row in records if row["split"] == split))
            for split in SPLITS
        },
        "boxes": {
            split: {
                str(cls): sum(
                    int(row[f"boxes_{cls}"])
                    for row in records
                    if row["split"] == split
                )
                for cls in (0, 1)
            }
            for split in SPLITS
        },
        "images": len(records),
        "duplicate_groups": duplicate_groups,
        "repeated_ids": repeated_ids,
        "official_split_comparison": official_comparison,
        "examples": examples,
        "errors": errors,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if errors:
        print(f"Auditoria falhou com {len(errors)} erro(s). Veja {output / 'summary.json'}")
        raise SystemExit(1)

    yaml = "\n".join(
        [
            f"train: {json.dumps(str(root / 'train' / 'images'), ensure_ascii=False)}",
            f"val: {json.dumps(str(root / 'val' / 'images'), ensure_ascii=False)}",
            f"test: {json.dumps(str(root / 'test' / 'images'), ensure_ascii=False)}",
            "nc: 2",
            f"names: {json.dumps(list(class_names), ensure_ascii=False)}",
            "",
        ]
    )
    (output / "dfire.yaml").write_text(yaml, encoding="utf-8")
    print(f"Auditoria aprovada: {len(records)} imagens. YAML: {output / 'dfire.yaml'}")


if __name__ == "__main__":
    main()
