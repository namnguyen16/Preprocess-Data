from __future__ import annotations

import argparse
from pathlib import Path


def collect_samples(skeleton_root: Path) -> tuple[list[str], list[int], dict[str, int]]:
    class_dirs = sorted(path for path in skeleton_root.iterdir() if path.is_dir())
    if not class_dirs:
        raise FileNotFoundError(f"Khong tim thay thu muc class nao trong: {skeleton_root}")

    class_to_id = {class_dir.name: idx for idx, class_dir in enumerate(class_dirs)}

    sample_names: list[str] = []
    labels: list[int] = []

    for class_dir in class_dirs:
        skeleton_files = sorted(class_dir.rglob("*.skeleton"))
        for skeleton_file in skeleton_files:
            relative_name = skeleton_file.relative_to(skeleton_root).with_suffix("")
            sample_names.append(relative_name.as_posix())
            labels.append(class_to_id[class_dir.name])

    if not sample_names:
        raise FileNotFoundError(f"Khong tim thay file .skeleton nao trong: {skeleton_root}")

    return sample_names, labels, class_to_id


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tao skes_available_name.txt va label.txt tu folder skeletons."
    )
    parser.add_argument(
        "--skeleton-root",
        type=Path,
        default=Path("skeletons"),
        help="Thu muc goc chua cac thu muc class va file .skeleton",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("statistics"),
        help="Thu muc output cho skes_available_name.txt va label.txt",
    )
    parser.add_argument(
        "--mapping-file",
        type=Path,
        default=Path("statistics/class_names.txt"),
        help="File optional luu mapping class_name -> class_id",
    )
    args = parser.parse_args()

    skeleton_root = args.skeleton_root.resolve()
    output_dir = args.output_dir.resolve()
    mapping_file = args.mapping_file.resolve()

    sample_names, labels, class_to_id = collect_samples(skeleton_root)

    skes_name_file = output_dir / "skes_available_name.txt"
    label_file = output_dir / "label.txt"

    write_lines(skes_name_file, sample_names)
    write_lines(label_file, [str(label) for label in labels])
    write_lines(mapping_file, [f"{idx}\t{name}" for name, idx in class_to_id.items()])

    print(f"Saved {len(sample_names)} sample names to: {skes_name_file}")
    print(f"Saved {len(labels)} labels to: {label_file}")
    print("Class mapping:")
    for class_name, class_id in class_to_id.items():
        print(f"  {class_id}: {class_name}")


if __name__ == "__main__":
    main()
