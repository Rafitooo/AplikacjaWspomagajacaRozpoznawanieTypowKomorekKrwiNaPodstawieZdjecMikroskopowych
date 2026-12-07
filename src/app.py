import os
import json
import threading
import re
import hashlib
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, jsonify, abort
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

app = Flask(__name__)

CLASSES = ['BA', 'BL', 'BNE', 'EO', 'LY', 'MMY', 'MO', 'MY', 'PC', 'PLY', 'PMY', 'SNE', 'VLY']

CLASS_NAMES_PL = {
    'BA': 'Bazofil (BA)',
    'BL': 'Blast (BL)',
    'BNE': 'Neutrofil pałeczkowaty (BNE)',
    'EO': 'Eozynofil (EO)',
    'LY': 'Limfocyt typowy (LY)',
    'MMY': 'Metamielocyt (MMY)',
    'MO': 'Monocyt (MO)',
    'MY': 'Mielocyt (MY)',
    'PC': 'Komórka plazmatyczna (PC)',
    'PLY': 'Prolimfocyt (PLY)',
    'PMY': 'Promielocyt (PMY)',
    'SNE': 'Neutrofil segmentowany (SNE)',
    'VLY': 'Limfocyt atypowy (VLY)'
}

#historia analiz i model wybrany przez dewelopera
BASE_DIR = os.path.dirname(__file__)
HISTORY_FILE = os.path.join(BASE_DIR, 'history.json')
SETTINGS_FILE = os.path.join(BASE_DIR, 'model_settings.json')

#folder do zapisywania przesłanych obrazów
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'static', 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

if os.path.exists(HISTORY_FILE):
    with open(HISTORY_FILE, 'r', encoding='utf-8') as file:
        history = json.load(file)
else:
    history = []

if os.path.exists(SETTINGS_FILE):
    with open(SETTINGS_FILE, 'r', encoding='utf-8') as file:
        ACTIVE_MODEL = json.load(file)['active_model']
else:
    ACTIVE_MODEL = 'resnet50'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#ResNet18/34/50/101/152 oraz warianty, np. resnet50_v2
MODEL_PATTERN = re.compile(r"resnet(?:18|34|50|101|152)(?:_[a-z0-9]+)*")

def available_models():
    reports_root = Path(BASE_DIR) / 'reports'

    if not reports_root.is_dir():
        return []

    return sorted(
        folder.name
        for folder in reports_root.iterdir()
        if folder.is_dir()
        and MODEL_PATTERN.fullmatch(folder.name)
        and (folder / f'best_{folder.name}_wbc.pth').is_file()
        and (folder / f'best_{folder.name}_wbc.pth').stat().st_size > 1_000_000
        and (folder / 'test_metrics.json').is_file()
    )


def load_model(model_name):
    if model_name not in available_models():
        raise ValueError(f'Nieznany lub niegotowy model: {model_name}')

    architecture = model_name.split('_', 1)[0]

    loaded_model = models.get_model(
        architecture,
        weights=None
    )

    loaded_model.fc = nn.Linear(
        loaded_model.fc.in_features,
        len(CLASSES)
    )

    model_path = (Path(BASE_DIR) / 'reports' / model_name / f'best_{model_name}_wbc.pth')

    state = torch.load(
        model_path,
        map_location='cpu',
        weights_only=True
    )

    loaded_model.load_state_dict(
        state,
        strict=True
    )

    loaded_model.to(device)
    loaded_model.eval()

    return loaded_model


choices = available_models()

if ACTIVE_MODEL not in choices:
    if 'resnet50' in choices:
        ACTIVE_MODEL = 'resnet50'
    elif choices:
        ACTIVE_MODEL = choices[0]
    else:
        ACTIVE_MODEL = None

model = (
    load_model(ACTIVE_MODEL)
    if ACTIVE_MODEL else None
)

transform = transforms.Compose([
    transforms.Resize((368, 368)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

#przegląd danych treningowych oraz wyników ewaluacji
DATASET_ROOT = Path(BASE_DIR).parent / 'data' / 'wbcbench'
DATASET_RESULTS = Path(BASE_DIR) / 'dataset_predictions'
DATASET_SPLITS = ('train', 'val', 'test')
DATASET_EVAL_SPLITS = ('val', 'test')
DATASET_IMAGE_SPLITS = ('phase1_train', 'phase2_train', 'val', 'test')
DATASET_FOLDERS = {
    'train': ('phase1_train', 'phase2_train'),
    'val': ('val',),
    'test': ('test',)
}
DATASET_EXTENSIONS = {'.jpg', '.jpeg', '.png'}

DATASET_JOBS = {}
DATASET_JOB_LOCK = threading.Lock()
@lru_cache(maxsize=3)

def dataset_images(split):
    images = []
    for source_split in DATASET_FOLDERS[split]:
        for label in CLASSES:
            folder = DATASET_ROOT / source_split / label
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                if path.is_file() and path.suffix.lower() in DATASET_EXTENSIONS:
                    images.append({
                        'label': label,
                        'filename': path.name,
                        'source_split': source_split
                    })
    return images

def dataset_exists(split):
    return all(
        (DATASET_ROOT / part).is_dir()
        for part in DATASET_FOLDERS[split]
    )

def dataset_checkpoint(model_name):
    return (
        Path(BASE_DIR) / 'reports' / model_name /
        f'best_{model_name}_wbc.pth'
    )

@lru_cache(maxsize=32)
def checkpoint_hash(checkpoint_path, mtime_ns, size):
    digest = hashlib.sha256()
    with open(checkpoint_path, 'rb') as file:
        for chunk in iter(lambda: file.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def read_dataset_predictions(model_name, split, image_count):
    path = DATASET_RESULTS / f'{model_name}_{split}.json'
    checkpoint = dataset_checkpoint(model_name)

    if not path.is_file() or not checkpoint.is_file():
        return None
    try:
        with path.open('r', encoding='utf-8') as file:
            data = json.load(file)
        saved = data.get('images')
        if not isinstance(saved, list):
            return None

        model_stat = checkpoint.stat()
        #sprawdzenie liczby obrazów i rozmiaru wag
        if ( data.get('model_size') != model_stat.st_size
            or data.get('image_count') != image_count
            or len(saved) != image_count):
            return None

        #nowsze JSON-y sprawdzamy po SHA-256, niezależnie od daty pobrania checkpointu.
        saved_hash = data.get('model_sha256')
        if saved_hash:
            current_hash = checkpoint_hash(
                str(checkpoint),
                model_stat.st_mtime_ns,
                model_stat.st_size
            )

            if saved_hash != current_hash:
                return None

        else:
            #zgodność ze starymi lokalnymi JSONami
            if (
                data.get('model_mtime_ns')
                != model_stat.st_mtime_ns
            ):
                return None

        #sprawdzenie, czy JSON odpowiada dokładnie obrazom posiadanym przez użytkownika.
        images = dataset_images(split)

        if len(images) != image_count:
            return None

        expected = {
            (item['label'], item['filename'])
            for item in images
        }
        actual = {(item['label'], item['filename']) for item in saved}
        if (
            len(expected) != image_count
            or len(actual) != image_count
            or expected != actual
        ):
            return None

        return saved

    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None

def calculate_dataset_predictions(model_name, split):
    key = f'{model_name}_{split}'

    try:
        images = dataset_images(split)

        with DATASET_JOB_LOCK:
            DATASET_JOBS[key]['total'] = len(images)

        if not images:
            raise RuntimeError('Brak obrazów w wybranym zbiorze.')

        selected_model = load_model(model_name)
        results = []
        batch_size = 8

        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                batch = images[start:start + batch_size]
                tensors = []

                for item in batch:
                    file_path = (DATASET_ROOT / item['source_split'] / item['label'] / item['filename'])

                    with Image.open(file_path) as image:
                        tensors.append(transform(image.convert('RGB')))

                inputs = torch.stack(tensors).to(device)

                probabilities = torch.softmax(selected_model(inputs), dim=1)

                values, indices = torch.topk(probabilities, k=3, dim=1)

                values = values.cpu().tolist()
                indices = indices.cpu().tolist()

                for item, top_values, top_indices in zip(
                    batch, values, indices
                ):
                    predicted = CLASSES[top_indices[0]]

                    results.append({
                        'label': item['label'],
                        'filename': item['filename'],
                        'source_split': item['source_split'],
                        'predicted': predicted,
                        'correct': predicted == item['label'],
                        'confidence': round(top_values[0] * 100, 2),
                        'top3': [
                            {
                                'label': CLASSES[index],
                                'score': round(value * 100, 2)
                            }
                            for index, value in zip(
                                top_indices, top_values
                            )
                        ]
                    })

                with DATASET_JOB_LOCK:
                    DATASET_JOBS[key]['done'] = len(results)

        DATASET_RESULTS.mkdir(parents=True, exist_ok=True)

        checkpoint_stat = dataset_checkpoint(model_name).stat()

        output = {
            'model_mtime_ns': checkpoint_stat.st_mtime_ns,
            'model_size': checkpoint_stat.st_size,
            'model_sha256': checkpoint_hash(
                str(dataset_checkpoint(model_name)),
                checkpoint_stat.st_mtime_ns,
                checkpoint_stat.st_size
            ),
            'image_count': len(images),
            'images': results
        }

        destination = DATASET_RESULTS / f'{key}.json'
        temporary = DATASET_RESULTS / f'{key}.tmp'

        with temporary.open('w', encoding='utf-8') as file:
            json.dump(output, file, ensure_ascii=False)

        os.replace(temporary, destination)

        with DATASET_JOB_LOCK:
            DATASET_JOBS[key]['status'] = 'done'

    except Exception as error:
        with DATASET_JOB_LOCK:
            DATASET_JOBS[key]['status'] = 'error'
            DATASET_JOBS[key]['error'] = str(error)

def ensure_dataset_predictions(model_name, split):
    if split not in DATASET_EVAL_SPLITS:
        return

    if model_name not in available_models():
        return

    if not dataset_exists(split):
        return

    images = dataset_images(split)

    if not images:
        return

    saved = read_dataset_predictions(
        model_name,
        split,
        len(images)
    )

    if saved is not None:
        return

    key = f'{model_name}_{split}'

    with DATASET_JOB_LOCK:
        previous = DATASET_JOBS.get(key, {})

        if previous.get('status') in ('running', 'error'):
            return

        if any(job.get('status') == 'running' for job in DATASET_JOBS.values()):
            return

        DATASET_JOBS[key] = {
            'status': 'running',
            'done': 0,
            'total': len(images),
            'error': ''
        }

    threading.Thread(target=calculate_dataset_predictions, args=(model_name, split), daemon=True).start()

def dataset_filters():
    model_name = request.args.get(
    'model',
    ACTIVE_MODEL or (
        available_models()[0]
        if available_models()
        else 'resnet50'
    )
)
    split = request.args.get('split', 'test')
    actual = request.args.get('actual', 'all')
    predicted = request.args.get('predicted', 'all')
    status = request.args.get('status', 'all')
    search = request.args.get('search', '').strip()[:120]

    if (
        model_name not in available_models()
        or split not in DATASET_SPLITS
        or actual not in ('all', *CLASSES)
        or predicted not in ('all', *CLASSES)
        or status not in ('all', 'correct', 'incorrect')
    ):
        abort(400)

    # Dla treningu nie wykonujemy ani nie pokazujemy predykcji.
    if split == 'train':
        predicted = 'all'
        status = 'all'

    return model_name, split, actual, predicted, status, search


def filtered_dataset(model_name, split, actual, predicted, status, search):
    all_images = dataset_images(split)

    #zbiór treningowy służy wyłącznie do przeglądania obrazów.
    predictions = (
        read_dataset_predictions(model_name, split, len(all_images))
        if split in DATASET_EVAL_SPLITS else None
    )
    has_predictions = predictions is not None
    rows = predictions if has_predictions else all_images

    if not has_predictions and (predicted != 'all' or status != 'all'):
        filtered = []
    else:
        filtered = [
            item for item in rows
            if (actual == 'all' or item['label'] == actual)
            and (predicted == 'all' or item.get('predicted') == predicted)
            and (
                status == 'all'
                or (status == 'correct' and item.get('correct') is True)
                or (status == 'incorrect' and item.get('correct') is False)
            )
            and (not search or search.lower() in item['filename'].lower())
        ]

    return len(all_images), filtered, has_predictions


@app.route('/dataset')
def dataset_view():
    model_name, split, actual, predicted, status, search = dataset_filters()

    ensure_dataset_predictions(model_name, split)

    total, filtered, has_predictions = filtered_dataset(model_name, split, actual, predicted, status, search)

    key = f'{model_name}_{split}'
    with DATASET_JOB_LOCK:
        job = DATASET_JOBS.get(key, {}).copy() if split != 'train' else {}

    return render_template(
        'laboratory.html',
        browser_tab='dataset',
        browser={
            'model': model_name,
            'split': split,
            'actual': actual,
            'predicted': predicted,
            'status': status,
            'search': search,
            'images': filtered[:60],
            'total': total,
            'filtered_total': len(filtered),
            'has_predictions': has_predictions,
            'job': job,
            'data_exists': dataset_exists(split),
            'checkpoint_exists': (
                dataset_checkpoint(model_name).is_file()
                if split != 'train' else True
            )
        },
        active_model=ACTIVE_MODEL,
        class_names=CLASS_NAMES_PL,
        classes=CLASSES,
        models=available_models()
    )


@app.route('/dataset/items')
def dataset_items():
    model_name, split, actual, predicted, status, search = dataset_filters()

    try:
        offset = int(request.args.get('offset', 0))
    except ValueError:
        abort(400)
    if offset < 0:
        abort(400)

    _, filtered, has_predictions = filtered_dataset(
        model_name, split, actual, predicted, status, search
    )

    batch = filtered[offset:offset + 60]
    return jsonify({
        'total': len(filtered),
        'items': [
            {
                **item,
                'url': url_for(
                    'dataset_image',
                    split=item.get('source_split', split),
                    label=item['label'],
                    filename=item['filename']
                ),
                'has_predictions': has_predictions
            }
            for item in batch
        ]
    })

@app.route('/dataset/progress')
def dataset_progress():
    model_name = request.args.get('model', '')
    split = request.args.get('split', '')

    if (
        model_name not in available_models()
        or split not in DATASET_EVAL_SPLITS
    ):
        abort(400)

    key = f'{model_name}_{split}'

    with DATASET_JOB_LOCK:
        progress = DATASET_JOBS.get(key, {}).copy()

    return jsonify(progress)


@app.route('/dataset/image/<split>/<label>/<filename>')
def dataset_image(split, label, filename):
    if (
        split not in DATASET_IMAGE_SPLITS
        or label not in CLASSES
        or Path(filename).suffix.lower() not in DATASET_EXTENSIONS
    ):
        abort(404)

    return send_from_directory(
        DATASET_ROOT / split / label, filename
    )

@app.route("/", methods=['GET', 'POST'])
def home():
    image_path = None
    result = None
    confidence = None
    top_alternatives = None
    all_probabilities = []
    selected = None

    if request.method == 'POST':
        if 'file' in request.files:
            file = request.files['file']
            if file.filename != '':
                if model is None:
                    abort(503, description='Brak lokalnych wag modelu.')
                analysis_id = datetime.now().strftime('%Y%m%d%H%M%S%f')
                filename = analysis_id + '.jpg'
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)

                image = Image.open(file.stream).convert('RGB')
                image.save(file_path)
                
                input_tensor = transform(image).unsqueeze(0).to(device)
                with torch.no_grad():
                    outputs = model(input_tensor)
                    probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
                    top_probabilities, top_index = torch.topk(probabilities, 3)

                short_label = CLASSES[top_index[0].item()]
                result = CLASS_NAMES_PL.get(short_label, short_label)
                confidence = f"{top_probabilities[0].item() * 100:.2f}%"

                top_alternatives = []
                for i in range(1, 3):
                    alt_label = CLASSES[top_index[i].item()]
                    alt_name = CLASS_NAMES_PL.get(alt_label, alt_label)
                    alt_conf = f"{top_probabilities[i].item() * 100:.2f}%"
                    top_alternatives.append((alt_name, alt_conf))

                probabilities_dict = {}
                for i, code in enumerate(CLASSES):
                    probabilities_dict[code] = round(probabilities[i].item() * 100, 2)
                history.insert(0, {
                    'id': analysis_id,
                    'date': datetime.now().strftime('%d.%m.%Y %H:%M'),
                    'filename': filename,
                    'model': ACTIVE_MODEL,
                    'prediction': short_label,
                    'confidence': confidence,
                    'probabilities': probabilities_dict,
                    'corrected_label': None
                })
                with open(HISTORY_FILE, 'w', encoding='utf-8') as file:
                    json.dump(history, file, indent=4, ensure_ascii=False)
                return redirect(url_for('home', analysis_id=analysis_id))

    #odczyt wybranej analizy z historii
    for item in history:
        if item['id'] == request.args.get('analysis_id'):
            selected = item
            break

    if selected:
        image_path = url_for('static', filename='uploads/' + selected['filename'])
        result = CLASS_NAMES_PL[selected['prediction']]
        confidence = selected['confidence']

        all_probabilities = [
            (CLASS_NAMES_PL[code], value)
            for code, value in selected['probabilities'].items()
        ]

        all_probabilities.sort(key=lambda item: item[1], reverse=True)

        top_alternatives = [
            (name, f'{value:.2f}%')
            for name, value in all_probabilities[1:3]
        ]

    return render_template(
        'laboratory.html',
        image_path=image_path,
        result=result,
        confidence=confidence,
        alternatives=top_alternatives,
        all_probabilities=all_probabilities,
        history=history,
        selected=selected,
        class_names=CLASS_NAMES_PL,
        active_model=ACTIVE_MODEL,
        browser_tab='analysis'
    )

#ręczna korekta etykiety
@app.route('/correct/<analysis_id>', methods=['POST'])
def correct_label(analysis_id):
    new_label = request.form['new_label']

    if new_label in CLASSES:
        for item in history:
            if item['id'] == analysis_id:
                item['corrected_label'] = new_label

                with open(HISTORY_FILE, 'w', encoding='utf-8') as file:
                    json.dump(history, file, indent=4, ensure_ascii=False)

                break

    return redirect(url_for('home', analysis_id=analysis_id))

#zmiana modelu aktywnego w laboratorium
@app.route('/set-active-model', methods=['POST'])
def set_active_model():
    global ACTIVE_MODEL, model
    new_model = request.form['active_model']
    if new_model in available_models():
        path = os.path.join(BASE_DIR, 'reports', new_model, f'best_{new_model}_wbc.pth')
        if not os.path.exists(path):
            return 'Najpierw wytrenuj i zapisz wybrany model.', 400
        model = load_model(new_model)
        ACTIVE_MODEL = new_model
        with open(SETTINGS_FILE, 'w', encoding='utf-8') as file:
            json.dump({'active_model': ACTIVE_MODEL}, file, indent=4)
    return redirect(url_for(
        'developer',
        model=request.form.get('view_model', 'resnet50'),
        tab=request.form.get('tab', 'classes'),
        cell=request.form.get('cell', 'all'),
        split=request.form.get('split', 'test')
    ))

#odczyt raportów
def read_json(path):
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as file:
            return json.load(file)
    return None

@app.route('/developer')
def developer():
    choices = available_models()

    if not choices:
        abort(404, description='Brak wytrenowanych modeli.')

    selected_model = request.args.get('model', ACTIVE_MODEL or choices[0])

    if selected_model not in choices:
        abort(404)
    selected_class = request.args.get('cell', 'all')
    split = request.args.get('split', 'test')
    tab = request.args.get('tab', 'classes')

    report_dir = os.path.join(BASE_DIR, 'reports', selected_model)

    #dane o zbiorze 
    dataset = read_json(
        os.path.join(BASE_DIR, '..', 'data', 'wbcbench', 'dataset_info.json')
    )
    #parametry treningu i historia uczenia
    parameters = read_json(
        os.path.join(report_dir, 'training_params.json')
    )
    training_history = read_json(
        os.path.join(report_dir, 'training_history.json')
    )
    #wyniki walidacyjne lub testowe
    metrics = read_json(
        os.path.join(report_dir, f'{split}_metrics.json')
    )
    #wyniki obu sieci do porównania
    comparison = {}

    for name in choices:
        comparison[name] = read_json(os.path.join(BASE_DIR, 'reports', name, f'{split}_metrics.json'))

    max_count = (max(dataset.get('counts', {}).get('train', {}).values(),default=1) if dataset else 1)

    #statystyki wybranej klasy
    selected_stats = None
    confusion_row = []

    if selected_class != 'all' and metrics:
        i = CLASSES.index(selected_class)
        cm = metrics['confusion_matrix']

        correct = cm[i][i]
        predicted_total = sum(row[i] for row in cm)
        actual_total = sum(cm[i])

        precision = round(100 * correct / predicted_total, 2) if predicted_total else 0
        recall = round(100 * correct / actual_total, 2) if actual_total else 0
        f1 = round(2 * precision * recall / (precision + recall), 2) if precision + recall else 0

        selected_stats = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': actual_total,
            'correct': correct,
            'errors': actual_total - correct
        }

        confusion_row = list(zip(CLASSES, cm[i]))

    return render_template(
        'developer.html',
        model_name=selected_model,
        active_model=ACTIVE_MODEL,
        selected_class=selected_class,
        split=split,
        tab=tab,
        dataset=dataset,
        parameters=parameters,
        training_history=training_history,
        metrics=metrics,
        comparison=comparison,
        max_count=max_count,
        selected_stats=selected_stats,
        confusion_row=confusion_row,
        classes=CLASSES,
        class_names=CLASS_NAMES_PL,
        available_models=choices
    )

#wykresy treningów
@app.route('/reports/<model_name>/<filename>')
def report_image(model_name, filename):
    if model_name not in available_models():
        abort(404)
    return send_from_directory(os.path.join(BASE_DIR, 'reports', model_name), filename)

if __name__ == '__main__':
    app.run(debug=True)
