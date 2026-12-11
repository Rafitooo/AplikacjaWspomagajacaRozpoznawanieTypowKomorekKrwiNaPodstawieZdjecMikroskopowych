
import csv
import json
import os
import re

from pathlib import Path
from collections import Counter

from datasets import load_dataset, Image
from huggingface_hub import get_token, login


# 1. KONFIGURACJA

REPO_NAME = "Xin-Tian/wbcbench2026"
CONFIGURATION = "pristine"

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent

OUTPUT_DIR = PROJECT_DIR / "data" / "wbcbench"
TEMP_DIR = PROJECT_DIR / "data" / "wbcbench_in_progress"

SPLITS = {
    "phase1_train": "phase1_train",
    "phase2_train": "phase2_train",
    "phase2_eval": "val",
    "phase2_test": "test"
}

CLASSES = [
    "BA", "BL", "BNE", "EO", "LY", "MMY", "MO",
    "MY", "PC", "PLY", "PMY", "SNE", "VLY"
]


# 2. LOGOWANIE DO HUGGING FACE

def get_hf_token():

    token = os.environ.get("HF_TOKEN") or get_token()

    if not token:
        print("Brak logowania do Hugging Face.")
        login()
        token = get_token()

    if not token:
        raise RuntimeError(
            "Brak tokenu Hugging Face. "
            "Zaloguj się za pomocą 'hf auth login'."
        )

    return token


# 3. POBIERANIE I PRZYGOTOWANIE DANYCH

def pobierz_i_przygotuj_calosc():

    if OUTPUT_DIR.exists():
        raise RuntimeError(
            "Folder wbcbench już istnieje. "
            "Zmień nazwę starego folderu na wbcbench_old."
        )

    if TEMP_DIR.exists():
        raise RuntimeError(
            "Folder wbcbench_in_progress już istnieje. "
            "Sprawdź go przed ponownym uruchomieniem."
        )

    token = get_hf_token()

    TEMP_DIR.mkdir(parents=True)

    # Statystyki osobnych faz
    phase_counts = {
        split: Counter()
        for split in SPLITS.values()
    }

    phase_patients = {
        split: set()
        for split in SPLITS.values()
    }

    # Łączne statystyki TRAIN dla zgodności
    # z dotychczasową aplikacją Flask
    counts = {
        "train": Counter(),
        "val": Counter(),
        "test": Counter()
    }

    saved_images = set()
    total_downloaded = 0

    # Utworzenie katalogów wszystkich klas
    for target_split in SPLITS.values():
        for label in CLASSES:
            (TEMP_DIR / target_split / label).mkdir(
                parents=True,
                exist_ok=True
            )

    # Metadane pozwalają później powiązać
    # zdjęcie z jego patient_hash
    metadata_path = TEMP_DIR / "image_metadata.csv"

    with metadata_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as metadata_file:

        writer = csv.writer(metadata_file)

        writer.writerow([
            "source_split",
            "target_split",
            "image_id",
            "label",
            "patient_hash",
            "relative_path"
        ])

        for source_split, target_split in SPLITS.items():

            print("\nPobieranie:", source_split)
            print("Folder docelowy:", target_split)

            ds = load_dataset(
                REPO_NAME,
                CONFIGURATION,
                split=source_split,
                token=token
            )

            ds = ds.cast_column(
                "image",
                Image(decode=False)
            )

            for row in ds:

                image_id = str(row["image_id"])
                label = row["label"]
                patient = row["patient_hash"]

                if label not in CLASSES:
                    raise ValueError(
                        f"Nieznana klasa: {label}"
                    )

                if not patient:
                    raise ValueError(
                        f"Brak patient_hash: {image_id}"
                    )

                if not re.fullmatch(
                    r"[A-Za-z0-9_-]+",
                    image_id
                ):
                    raise ValueError(
                        f"Nieprawidłowe image_id: {image_id}"
                    )

                if row["wbcbench_split"] != source_split:
                    raise ValueError(
                        f"Niezgodny split dla {image_id}"
                    )

                if row["severity"] != "pristine":
                    raise ValueError(
                        f"Nieoczekiwana wersja obrazu: {image_id}"
                    )

                image_key = (source_split, image_id)

                if image_key in saved_images:
                    raise RuntimeError(
                        f"Powtórzony obraz: {image_key}"
                    )

                saved_images.add(image_key)

                filename = (
                    f"{source_split}_{image_id}.jpg"
                )

                relative_path = (
                    Path(target_split) / label / filename
                )

                file_path = TEMP_DIR / relative_path

                image_bytes = row["image"]["bytes"]

                if image_bytes is None:
                    raise RuntimeError(
                        f"Brak danych obrazu: {filename}"
                    )

                with open(file_path, "wb") as file:
                    file.write(image_bytes)

                # Statystyki osobnych faz
                phase_counts[target_split][label] += 1
                phase_patients[target_split].add(patient)

                # Łączne statystyki treningowe
                aggregate_split = (
                    "train"
                    if target_split in (
                        "phase1_train",
                        "phase2_train"
                    )
                    else target_split
                )

                counts[aggregate_split][label] += 1

                # Zapis metadanych pojedynczego obrazu
                writer.writerow([
                    source_split,
                    target_split,
                    image_id,
                    label,
                    patient,
                    relative_path.as_posix()
                ])

                total_downloaded += 1

            print("Zakończono:", source_split)


    # 4. KONTROLA PATIENT_HASH

    print("\nSprawdzanie rozłączności podzbiorów...")

    split_names = list(SPLITS.values())

    for i, first in enumerate(split_names):

        for second in split_names[i + 1:]:

            common = (
                phase_patients[first]
                & phase_patients[second]
            )

            print(
                f"Wspólne patient_hash "
                f"{first}/{second}: {len(common)}"
            )

            if common:
                raise RuntimeError(
                    "Wykryto wspólne identyfikatory "
                    "w różnych podzbiorach!"
                )


    # 5. PODSUMOWANIE

    print("\nLiczebność klas:")

    for split_name in split_names:

        print("\nZbiór:", split_name)

        for code in CLASSES:
            print(
                code, ":",
                phase_counts[split_name][code]
            )

        print(
            "Razem:",
            sum(phase_counts[split_name].values())
        )

        print(
            "Unikalne patient_hash:",
            len(phase_patients[split_name])
        )

    print("\nŁącznie obrazów:", total_downloaded)


    # 6. ZAPIS RAPORTU

    report = {
        "dataset": "WBCBench2026",
        "configuration": CONFIGURATION,
        "split_method": "official_patient_disjoint",
        "source_splits": SPLITS,

        # Zachowanie dotychczasowych pól
        "counts": {
            split: {
                label: counts[split][label]
                for label in CLASSES
            }
            for split in ["train", "val", "test"]
        },

        "totals": {
            split: sum(counts[split].values())
            for split in ["train", "val", "test"]
        },

        # Nowe pola dla osobnych faz
        "phase_counts": {
            split: {
                label: phase_counts[split][label]
                for label in CLASSES
            }
            for split in split_names
        },

        "phase_totals": {
            split: sum(phase_counts[split].values())
            for split in split_names
        },

        "unique_patient_hashes": {
            split: len(phase_patients[split])
            for split in split_names
        },

        "metadata_file": "image_metadata.csv"
    }

    with open(
        TEMP_DIR / "dataset_info.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )


    # 7. ZATWIERDZENIE GOTOWEJ BAZY

    TEMP_DIR.rename(OUTPUT_DIR)

    print("\nGotowe!")
    print("Baza została zapisana w:")
    print(OUTPUT_DIR.resolve())


if __name__ == "__main__":
    pobierz_i_przygotuj_calosc()
