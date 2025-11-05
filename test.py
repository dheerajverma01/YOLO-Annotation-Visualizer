import cv2
import os
import shutil
from pathlib import Path
import pandas as pd  # ✅ new import for Excel

# === Static mapping (edit as needed per folder run) ===
CLASS_NAMES = ["UP", "DTC", "UK"]

def _stable_color(idx: int):
    r = (37 * (idx + 1)) % 255
    g = (73 * (idx + 1)) % 255
    b = (149 * (idx + 1)) % 255
    return (max(50, b), max(50, g), max(50, r))

def _parse_yolo_line(line, img_w, img_h):
    parts = line.strip().split()
    if len(parts) < 5:
        raise ValueError("Line has fewer than 5 fields")
    class_id = int(float(parts[0]))
    x_c, y_c, bw, bh = map(float, parts[1:5])

    if max(x_c, y_c, bw, bh) > 1.5:
        x_center, y_center, box_w, box_h = x_c, y_c, bw, bh
    else:
        x_center, y_center = x_c * img_w, y_c * img_h
        box_w, box_h = bw * img_w, bh * img_h

    x_min = int(round(x_center - box_w / 2))
    y_min = int(round(y_center - box_h / 2))
    x_max = int(round(x_center + box_w / 2))
    y_max = int(round(y_center + box_h / 2))

    x_min = max(0, min(img_w - 1, x_min))
    y_min = max(0, min(img_h - 1, y_min))
    x_max = max(0, min(img_w - 1, x_max))
    y_max = max(0, min(img_h - 1, y_max))

    if x_max <= x_min or y_max <= y_min:
        raise ValueError("Box collapsed after clipping")
    return class_id, (x_min, y_min, x_max, y_max)

def _copy_to_dir_with_unique_name(src_path: Path, dest_dir: Path):
    dest = dest_dir / src_path.name
    if dest.exists():
        stem, ext = src_path.stem, src_path.suffix
        i = 1
        while True:
            candidate = dest_dir / f"{stem}_{i}{ext}"
            if not candidate.exists():
                dest = candidate
                break
            i += 1
    shutil.copy2(src_path, dest)
    return dest

def draw_yolo_boxes_on_folder(images_folder, labels_folder, output_folder,
                              missed_folder=r"D:\cursor\Rough\missed", preview=False):
    images_dir = Path(images_folder)
    labels_dir = Path(labels_folder)
    out_dir = Path(output_folder)
    missed_dir = Path(missed_folder)

    out_dir.mkdir(parents=True, exist_ok=True)
    missed_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

    total_images = 0
    images_with_labels = 0
    total_boxes = 0
    skipped_no_label = 0
    skipped_bad_image = 0
    missed_count = 0

    for img_path in images_dir.iterdir():
        if img_path.suffix.lower() not in exts:
            continue
        total_images += 1

        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            dest = _copy_to_dir_with_unique_name(img_path, missed_dir)
            skipped_no_label += 1
            missed_count += 1
            print(f"⚠️ No label for {img_path.name} → copied to missed: {dest}")
            continue

        image = cv2.imread(str(img_path))
        if image is None:
            print(f"❌ Could not read image: {img_path}")
            skipped_bad_image += 1
            continue

        h, w = image.shape[:2]
        try:
            with open(label_path, "r", encoding="utf-8") as f:
                lines = [ln for ln in (l.strip() for l in f) if ln]
        except UnicodeDecodeError:
            with open(label_path, "r", errors="ignore") as f:
                lines = [ln for ln in (l.strip() for l in f) if ln]

        box_count = 0
        for line in lines:
            try:
                class_id, (x_min, y_min, x_max, y_max) = _parse_yolo_line(line, w, h)
            except Exception as e:
                print(f"   ↪︎ Skipping line in {label_path.name}: {line!r} ({e})")
                continue

            color = _stable_color(class_id)
            cv2.rectangle(image, (x_min, y_min), (x_max, y_max), color, 2)

            # ✅ add label text from CLASS_NAMES
            if 0 <= class_id < len(CLASS_NAMES):
                label_txt = CLASS_NAMES[class_id]
            else:
                label_txt = f"Class {class_id}"

            (tw, th), baseline = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            y_text = max(0, y_min - 8)
            cv2.rectangle(image, (x_min, y_text - th - baseline), (x_min + tw + 6, y_text + baseline), color, -1)
            cv2.putText(image, label_txt, (x_min + 3, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            box_count += 1
            total_boxes += 1

        if box_count == 0:
            print(f"⚠️ No valid boxes found in: {label_path.name}")

        out_path = out_dir / img_path.name
        if cv2.imwrite(str(out_path), image):
            images_with_labels += 1
            print(f"✅ Saved: {out_path} (boxes: {box_count})")
        else:
            print(f"❌ Failed to write: {out_path}")

        if preview:
            cv2.imshow("Preview", image)
            cv2.waitKey(1)

    # ✅ Generate Excel summary of output + missed
    records = []
    for folder_name, folder_path in [("output", out_dir), ("missed", missed_dir)]:
        for img_file in folder_path.iterdir():
            if img_file.suffix.lower() in exts:
                records.append({"Folder": folder_name, "Image File Name": img_file.name})

    if records:
        df = pd.DataFrame(records)
        excel_path = images_dir.parent / "image_classification_mapping.xlsx"
        df.to_excel(excel_path, index=False)
        print(f"\n📊 Excel mapping saved to: {excel_path}")

    if preview:
        print("Press any key in the image window to close.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    print("\n---- Summary ----")
    print(f"Images scanned      : {total_images}")
    print(f"Saved with labels   : {images_with_labels}")
    print(f"Total boxes drawn   : {total_boxes}")
    print(f"Copied to missed    : {missed_count}")
    print(f"Skipped (no label)  : {skipped_no_label}")
    print(f"Skipped (bad image) : {skipped_bad_image}")

# ==== EDIT THESE PATHS ====
draw_yolo_boxes_on_folder(
    images_folder=r"D:\cursor\Rough\images",
    labels_folder=r"D:\cursor\Rough\labels",
    output_folder=r"D:\cursor\Rough\output",
    missed_folder=r"D:\cursor\Rough\missed",
    preview=False
)
