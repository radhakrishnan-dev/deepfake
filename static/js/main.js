// static/js/main.js
document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');

    // Drag and Drop Events
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            fileInput.files = e.dataTransfer.files;
            handleFileSelect(fileInput.files[0]);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length) {
            handleFileSelect(e.target.files[0]);
        }
    });
});

function handleFileSelect(file) {
    const isVideo = file.type.startsWith('video/');
    const isImage = file.type.startsWith('image/');

    if (!isVideo && !isImage) {
        showError("Invalid file type. Please upload an image or video.");
        return;
    }

    // Limit client side size
    const maxSize = 100 * 1024 * 1024; // 100MB
    if (file.size > maxSize) {
        showError("File size exceeds 100MB limit.");
        return;
    }

    uploadAndAnalyze(file, isVideo);
}

async function uploadAndAnalyze(file, isVideo) {
    // UI Transitions
    document.querySelector('.upload-section').classList.add('hidden');
    document.getElementById('errorState').classList.add('hidden');
    document.getElementById('resultsSection').classList.add('hidden');
    
    const loadingState = document.getElementById('loadingState');
    document.getElementById('loadingText').innerText = isVideo ? "Extracting frames and processing video..." : "Analyzing Image pixels...";
    loadingState.classList.remove('hidden');

    const formData = new FormData();
    formData.append('file', file);
    
    const endpoint = isVideo ? '/predict/video' : '/predict/image';

    try {
        const response = await fetch(endpoint, {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Server error occurred");
        }

        displayResults(data);

    } catch (error) {
        console.error("Error:", error);
        showError(error.message);
    }
}

function displayResults(data) {
    document.getElementById('loadingState').classList.add('hidden');
    document.getElementById('resultsSection').classList.remove('hidden');

    const verdictBanner = document.getElementById('verdictBanner');
    const verdictIcon = document.getElementById('verdictIcon');
    const isFake = data.verdict === 'FAKE';

    // Banner Styling
    verdictBanner.className = `verdict-banner ${isFake ? 'fake' : 'real'}`;
    verdictIcon.className = `fa-solid ${isFake ? 'fa-triangle-exclamation' : 'fa-circle-check'}`;
    
    document.getElementById('finalVerdict').innerText = data.verdict;
    document.getElementById('finalVerdict').style.color = isFake ? "var(--danger)" : "var(--success)";
    document.getElementById('confidenceScore').innerText = `${data.confidence.toFixed(1)}%`;

    // Process Scores smoothly
    const s = data.scores;
    const cnnVal = s.cnn_score !== undefined ? s.cnn_score : s.max_cnn_score;
    const forVal = s.forensic_score !== undefined ? s.forensic_score : s.avg_forensic_score;
    const mixVal = s.combined_score;

    setTimeout(() => {
        updateBar('cnnProgress', 'cnnScoreTxt', cnnVal);
        updateBar('forensicProgress', 'forensicScoreTxt', forVal);
        updateBar('ensembleProgress', 'ensembleScoreTxt', mixVal);
    }, 100);

    // Risk Level
    const riskEl = document.getElementById('riskLevelTxt');
    riskEl.innerText = data.risk_level;
    riskEl.className = `${data.risk_level.toLowerCase()}-risk`;

    // Heatmap Overlay
    const heatmapImg = document.getElementById('heatmapImg');
    const heatmapContainer = document.getElementById('heatmapContainer');
    
    if (data.heatmap_url) {
        heatmapImg.src = `${data.heatmap_url}?t=${new Date().getTime()}`; // Cache busting
        heatmapContainer.style.display = 'block';
    } else {
        heatmapContainer.style.display = 'none';
        if (isFake) {
           console.log("No heatmap generated.");
        }
    }
}

function updateBar(barId, txtId, value) {
    // Guard against undefined
    if(value === undefined) value = 0;
    
    // Convert 0-1 score to percentage
    const percentage = (value * 100).toFixed(1);
    const fillEl = document.getElementById(barId);
    
    fillEl.style.width = `${percentage}%`;
    document.getElementById(txtId).innerText = `${percentage}% (${value.toFixed(3)})`;
    
    // Green (0-0.4), Yellow (0.4-0.6), Red (0.6+)
    if (value < 0.4) fillEl.style.backgroundColor = "var(--success)";
    else if (value < 0.6) fillEl.style.backgroundColor = "var(--warning)";
    else fillEl.style.backgroundColor = "var(--danger)";
}

function showError(message) {
    document.getElementById('loadingState').classList.add('hidden');
    const errorState = document.getElementById('errorState');
    document.getElementById('errorText').innerText = message;
    errorState.classList.remove('hidden');
}

// Attach to window so onclick="" can reach it
window.resetUI = function() {
    document.getElementById('resultsSection').classList.add('hidden');
    document.getElementById('errorState').classList.add('hidden');
    document.querySelector('.upload-section').classList.remove('hidden');
    document.getElementById('fileInput').value = '';
};
