function previewImage(event) {
    var input = event.target;

    var reader = new FileReader();
    reader.onload = function() {
        var output = document.getElementById('output-left');
        output.src = reader.result;
        output.style.display = 'block';
    }
    reader.readAsDataURL(input.files[0]);

    if (input.files && input.files[0]) {
        var fileName = input.files[0].name;
        document.getElementById('fileNameText').innerText = "Wybrany plik: " + fileName;
    }
}

var zoom = 1;
function changeZoom(value) {
    zoom = zoom + value;
    if (zoom < 1) zoom = 1;
    if (zoom > 4) zoom = 4;
    document.getElementById('output-left').style.transform =
        'scale(' + zoom + ')';
}

function resetZoom() {
    zoom = 1;
    document.getElementById('output-left').style.transform = 'scale(1)';
}

function showLoading() {
    var button = document.getElementById('analyzeButton');
    button.innerText = 'Trwa analiza...';
    button.disabled = true;
}


function openDatasetPreview(button) {
    const dialog = document.getElementById('datasetDialog');

    if (!dialog) return;

    document.getElementById('datasetDialogImage').src =
        button.dataset.src;

    document.getElementById('datasetDialogFilename').textContent =
        button.dataset.filename;

    document.getElementById('datasetDialogActual').textContent =
        button.dataset.actual;

    const prediction = button.dataset.predicted;

    document.getElementById('datasetDialogPredicted').textContent =
    prediction
        ? prediction + ' (' + button.dataset.confidence + '%)'
        : (button.dataset.split === 'train'
            ? 'Nie dotyczy (podgląd zdjęcia treningowego)'
            : 'Nie obliczono');

    const top3 = JSON.parse(button.dataset.top3 || '[]');

    document.getElementById('datasetDialogTop3').textContent =
        top3.length
            ? 'Top-3: ' + top3.map(
                item => item.label + ' ' +
                item.score.toFixed(2) + '%'
            ).join(' · ')
            : '';

    dialog.showModal();
}


function closeDatasetPreview() {
    const dialog = document.getElementById('datasetDialog');

    if (dialog) {
        dialog.close();
    }
}

const datasetProgress = document.getElementById('datasetProgress');

if (datasetProgress) {
    const progressUrl = datasetProgress.dataset.progressUrl;

    async function refreshDatasetProgress() {
        try {
            const response = await fetch(progressUrl);

            if (!response.ok) {
                throw new Error(
                    'Nie udało się odczytać postępu.'
                );
            }

            const progress = await response.json();

            if (
                progress.status === 'done' ||
                progress.status === 'error'
            ) {
                window.location.reload();
                return;
            }

            datasetProgress.textContent =
                'Trwa obliczanie: ' +
                progress.done + '/' + progress.total;

            window.setTimeout(
                refreshDatasetProgress,
                1200
            );

        } catch (error) {
            datasetProgress.textContent =
                'Nie udało się odczytać postępu. Odśwież stronę.';
        }
    }

    refreshDatasetProgress();
}


/* Dołączanie kolejnych zdjęć podczas przewijania */
const datasetGallery = document.getElementById('datasetGallery');

if (datasetGallery) {
    const grid = document.getElementById('datasetGrid');
    const counter = document.getElementById('datasetLoading');
    const total = Number(datasetGallery.dataset.total);
    let offset = Number(datasetGallery.dataset.nextOffset);
    let loading = false;

    async function loadMoreDatasetImages() {
        if (loading || offset >= total) return;

        loading = true;
        counter.textContent = 'Wczytywanie zdjęć...';

        try {
            const url = new URL(
                datasetGallery.dataset.itemsUrl,
                window.location.href
            );
            url.searchParams.set('offset', String(offset));

            const response = await fetch(url);
            if (!response.ok) {
                throw new Error('Błąd pobierania zdjęć');
            }

            const data = await response.json();

            for (const item of data.items) {
                const button = document.createElement('button');
                button.type = 'button';
                button.className = 'dataset-card';

                button.dataset.split = datasetGallery.dataset.split;
                button.dataset.src = item.url;
                button.dataset.filename = item.filename;
                button.dataset.actual = item.label;
                button.dataset.predicted = item.predicted || '';
                button.dataset.confidence = item.confidence ?? '';
                button.dataset.top3 = JSON.stringify(item.top3 || []);

                button.addEventListener('click', () => {
                    openDatasetPreview(button);
                });

                const img = document.createElement('img');
                img.loading = 'lazy';
                img.src = item.url;
                img.alt = 'Komórka ' + item.label;

                const detail = document.createElement('span');
                detail.className = 'dataset-card-info';

                const label = document.createElement('strong');
                label.textContent = item.label;
                detail.appendChild(label);

                if (item.has_predictions) {
                    const chip = document.createElement('span');

                    chip.className = 'dataset-chip ' +
                        (item.correct ? 'correct' : 'incorrect');

                    chip.textContent = item.correct
                        ? 'Poprawne'
                        : 'Błędne';

                    const prediction = document.createElement('small');
                    prediction.textContent =
                        'Model: ' + item.predicted + ' · ' +
                        Number(item.confidence).toFixed(2) + '%';

                    detail.append(chip, prediction);

                } else if (datasetGallery.dataset.split !== 'train') {
                    const missing = document.createElement('small');
                    missing.textContent = 'Brak obliczonej predykcji';
                    detail.appendChild(missing);
                }

                button.append(img, detail);
                grid.appendChild(button);
            }

            if (data.items.length === 0) {
                offset = total;
            } else {
                offset += data.items.length;
            }

            counter.textContent = `${offset} z ${total} zdjęć`;

        } catch (error) {
            counter.textContent =
                'Nie udało się wczytać zdjęć. Przewiń ponownie.';
        } finally {
            loading = false;
        }

        if (
            offset < total &&
            datasetGallery.scrollHeight <=
                datasetGallery.clientHeight + 350
        ) {
            loadMoreDatasetImages();
        }
    }

    counter.textContent = `${offset} z ${total} zdjęć`;

    datasetGallery.addEventListener('scroll', () => {
        if (
            datasetGallery.scrollTop +
            datasetGallery.clientHeight >=
            datasetGallery.scrollHeight - 450
        ) {
            loadMoreDatasetImages();
        }
    });

    if (
        offset < total &&
        datasetGallery.scrollHeight <=
            datasetGallery.clientHeight + 350
    ) {
        loadMoreDatasetImages();
    }
}
