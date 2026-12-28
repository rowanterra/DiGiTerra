// --- Sample map of Data Exploration -------------------------------------------
// The rows of the file as points in two dimensions (/sample-map). PCA shows the two
// directions with the largest variance. t-SNE keeps near neighbors together. The
// server computes the map, draws the figure, and writes the sentences under it.

const SAMPLE_MAP_HELP = {
    sampleMapType: 'PCA plots the two directions with the largest variance. t-SNE plots similar samples close together, and the distance between two groups has no meaning.',
    sampleMapColor: 'Colors the points by the values of one column, and the color does not move a point. Columns to explore sets the columns of the map.',
    sampleMapPerplexity: 'About how many neighbors t-SNE uses for each sample, usually 5 to 50. The value must be less than the number of samples. Empty uses 30, or less for a small table.',
    sampleMapSeed: 'Empty starts t-SNE from the PCA map, so the same data gives the same map. A whole number starts t-SNE from random positions.',
};

/* eslint-disable-next-line no-unused-vars */
function sampleMapPanelHtml() {
    const names = Array.isArray(window.uploadedColumnNames) ? window.uploadedColumnNames : [];
    const options = names
        .map((name) => `<option value="${escapeHtml(String(name))}">${escapeHtml(String(name))}</option>`)
        .join('');
    return `
        <div class="sample-map-graphic" id="sampleMapPanel">
            <div class="matrix-heading">
                <h3>Sample Map</h3>
                <span class="matrix-control"><label for="sampleMapType">Map type</label>
                <select id="sampleMapType">
                    <option value="pca">PCA</option>
                    <option value="tsne">t-SNE</option>
                </select></span>
                <span class="matrix-control"><label for="sampleMapColor">Color by</label>
                <select id="sampleMapColor">
                    <option value="">No color</option>
                    ${options}
                </select></span>
                <span class="matrix-control hidden" id="sampleMapPerplexityControl"><label for="sampleMapPerplexity">Perplexity</label>
                <input type="number" id="sampleMapPerplexity" min="1" step="any" placeholder="30"></span>
                <span class="matrix-control hidden" id="sampleMapSeedControl"><label for="sampleMapSeed">Seed</label>
                <input type="number" id="sampleMapSeed" min="0" step="1" placeholder="none"></span>
            </div>
            <div id="sampleMapError" class="hidden"></div>
            <p id="sampleMapStatus" class="field-note" role="status" aria-live="polite"></p>
            <div class="sample-map-body">
                <img id="sampleMapImage" class="hidden" alt="">
                <div class="sample-map-notes">
                    <p id="sampleMapSummary" class="sample-map-summary"></p>
                    <div id="sampleMapDownloads" class="corr-downloads"></div>
                    <details id="sampleMapMore" class="app-details hidden">
                        <summary>More about this map</summary>
                        <ul id="sampleMapText" class="sample-map-text"></ul>
                        <div id="sampleMapWeights"></div>
                    </details>
                </div>
            </div>
        </div>
    `;
}

function sampleMapWeightsTable(pca) {
    const box = document.getElementById('sampleMapWeights');
    if (!box) return;
    box.innerHTML = '';
    if (!pca || !Array.isArray(pca.weights) || !pca.weights.length) return;
    const wrapper = document.createElement('div');
    wrapper.className = 'model-stats-table-wrapper';
    const table = document.createElement('table');
    table.className = 'stats-table model-stats-table sample-map-weights';
    const caption = document.createElement('caption');
    caption.textContent = pca.weights_total > pca.weights.length
        ? `Column weights on PC1 and PC2: the ${pca.weights.length} largest of ${pca.weights_total}`
        : 'Column weights on PC1 and PC2';
    table.appendChild(caption);
    const head = document.createElement('tr');
    ['column', 'PC1', 'PC2'].forEach((label) => {
        const th = document.createElement('th');
        th.textContent = label;
        th.scope = 'col';
        head.appendChild(th);
    });
    const thead = document.createElement('thead');
    thead.appendChild(head);
    table.appendChild(thead);
    const body = document.createElement('tbody');
    pca.weights.forEach((row) => {
        const tr = document.createElement('tr');
        [String(row.column), Number(row.pc1).toFixed(3), Number(row.pc2).toFixed(3)].forEach((value) => {
            const td = document.createElement('td');
            td.textContent = value;
            tr.appendChild(td);
        });
        body.appendChild(tr);
    });
    table.appendChild(body);
    wrapper.appendChild(table);
    box.appendChild(wrapper);
}

function sampleMapDownloadLink(file, downloadName, label) {
    const link = document.createElement('a');
    link.href = `${withApiRoot('/download/' + file)}?download_name=${encodeURIComponent(downloadName)}${fileQuery(file)}`;
    link.addEventListener('click', (event) => {
        if (!downloadFile(file, downloadName)) event.preventDefault();
    });
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'export-button';
    button.textContent = label;
    link.appendChild(button);
    return link;
}

/* The request of the last Evaluate click (columns, blanks, zeros) is the base of each map request. */
/* eslint-disable-next-line no-unused-vars */
function initSampleMap(baseRequest) {
    const typeSelect = document.getElementById('sampleMapType');
    const colorSelect = document.getElementById('sampleMapColor');
    const perplexityInput = document.getElementById('sampleMapPerplexity');
    const seedInput = document.getElementById('sampleMapSeed');
    const image = document.getElementById('sampleMapImage');
    const errorBox = document.getElementById('sampleMapError');
    const status = document.getElementById('sampleMapStatus');
    const textList = document.getElementById('sampleMapText');
    const downloads = document.getElementById('sampleMapDownloads');
    if (!typeSelect || !colorSelect || !image) return;

    if (typeof window.attachParameterHelp === 'function') {
        Object.keys(SAMPLE_MAP_HELP).forEach((id) => {
            const control = document.getElementById(id);
            const label = document.querySelector(`label[for="${id}"]`);
            if (control && label) window.attachParameterHelp(label, `sample_map_${id}`, control, SAMPLE_MAP_HELP[id]);
        });
    }

    let serial = 0;
    const draw = async () => {
        const request = serial + 1;
        serial = request;
        const tsne = typeSelect.value === 'tsne';
        document.getElementById('sampleMapPerplexityControl').classList.toggle('hidden', !tsne);
        document.getElementById('sampleMapSeedControl').classList.toggle('hidden', !tsne);
        errorBox.innerHTML = '';
        hideElement(errorBox);
        status.textContent = tsne ? 'Computing the t-SNE map, and a large table takes up to a few minutes.' : 'Computing the PCA map.';
        image.style.opacity = '0.6';
        try {
            const response = await fetch('/sample-map', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    ...baseRequest,
                    method: typeSelect.value,
                    colorBy: colorSelect.value,
                    perplexity: tsne ? perplexityInput.value : '',
                    seed: tsne ? seedInput.value : '',
                }),
            });
            const data = await response.json().catch(() => ({}));
            // A later request replaced this one, so its answer is not drawn.
            if (request !== serial) return;
            status.textContent = '';
            image.style.opacity = '1';
            if (!response.ok) {
                showError(errorBox, data.error || `The map request failed (${response.status}).`);
                return;
            }
            keepFileMarks(data);
            image.src = `${data.image}${data.image.includes('?') ? '&' : '?'}t=${Date.now()}${fileQuery(data.image_file)}`;
            image.alt = (data.text && data.text[0]) || 'Sample map';
            image.classList.remove('hidden');
            document.getElementById('sampleMapSummary').innerHTML = columnNamesHtml(data.summary || '');
            document.getElementById('sampleMapMore').classList.remove('hidden');
            textList.innerHTML = '';
            (data.text || []).forEach((sentence) => {
                const item = document.createElement('li');
                item.innerHTML = columnNamesHtml(sentence);
                textList.appendChild(item);
            });
            sampleMapWeightsTable(data.pca);
            downloads.innerHTML = '';
            const stamp = formatDateTimeForFilename();
            downloads.appendChild(sampleMapDownloadLink(data.image_file, `dataexploration_sample_map_${data.method}_${stamp}.png`, 'Map PNG'));
            downloads.appendChild(sampleMapDownloadLink(data.coordinates_file, `dataexploration_sample_map_${data.method}_coordinates_${stamp}.csv`, 'Coordinates CSV'));
            if (data.pca && data.pca.weights_file) {
                downloads.appendChild(sampleMapDownloadLink(data.pca.weights_file, `dataexploration_sample_map_pca_weights_${stamp}.csv`, 'Weights CSV'));
            }
        } catch (error) {
            if (request !== serial) return;
            status.textContent = '';
            image.style.opacity = '1';
            showError(errorBox, `The map request failed: ${error.message || 'request error'}`);
        }
    };

    typeSelect.addEventListener('change', draw);
    colorSelect.addEventListener('change', draw);
    perplexityInput.addEventListener('change', draw);
    seedInput.addEventListener('change', draw);
    draw();
}
