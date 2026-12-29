const DEFAULT_REMOTE_API_BASE = "https://bindeptrai-oa-predicton-mlops.hf.space";
const LOCAL_HOSTNAMES = new Set(["localhost", "127.0.0.1", "::1"]);

function resolveApiBase() {
    if (window.OA_API_BASE !== undefined && window.OA_API_BASE !== null) {
        return String(window.OA_API_BASE).replace(/\/+$/, "");
    }
    const host = window.location.hostname || "";
    if (!host || LOCAL_HOSTNAMES.has(host) || host.endsWith(".hf.space")) {
        return "";
    }
    return DEFAULT_REMOTE_API_BASE;
}

const API_BASE = resolveApiBase();
const API_URL = `${API_BASE}/predict`;
const FEEDBACK_URL = `${API_BASE}/feedback`;
const HEALTH_URL = `${API_BASE}/health`;

let currentRequestId = null;
let currentPrediction = null;

const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const uploadSection = document.getElementById('upload-section');
const loadingContainer = document.getElementById('loading-container');
const resultSection = document.getElementById('result-section');
const resetBtn = document.getElementById('reset-btn');
const serverStatus = document.getElementById('server-status');
const serverStatusText = document.getElementById('server-status-text');

// Feedback elements
const feedbackContainer = document.getElementById('feedback-container');
const btnFeedbackYes = document.getElementById('btn-feedback-yes');
const btnFeedbackNo = document.getElementById('btn-feedback-no');
const correctedSelection = document.getElementById('corrected-selection');
const correctGradeSelect = document.getElementById('correct-grade-select');
const btnSubmitFeedback = document.getElementById('btn-submit-feedback');
const thankYouMsg = document.getElementById('thank-you-msg');

// --- Event Listeners ---
dropZone.addEventListener('click', () => fileInput.click());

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

    if (e.dataTransfer.files.length > 0) {
        handleFile(e.dataTransfer.files[0]);
    }
});

fileInput.addEventListener('change', () => {
    if (fileInput.files.length > 0) {
        handleFile(fileInput.files[0]);
    }
});

resetBtn.addEventListener('click', resetApp);

// Feedback Event Listeners
if (btnFeedbackYes) {
    btnFeedbackYes.addEventListener('click', async () => {
        btnFeedbackYes.classList.add('active');
        if (btnFeedbackNo) btnFeedbackNo.classList.remove('active');
        btnFeedbackYes.disabled = true;
        if (btnFeedbackNo) btnFeedbackNo.disabled = true;
        if (correctedSelection) correctedSelection.classList.add('hidden');
        
        await submitFeedback('correct', null);
    });
}

if (btnFeedbackNo) {
    btnFeedbackNo.addEventListener('click', () => {
        btnFeedbackNo.classList.add('active');
        if (btnFeedbackYes) btnFeedbackYes.classList.remove('active');
        if (correctedSelection) correctedSelection.classList.remove('hidden');
        if (thankYouMsg) thankYouMsg.classList.add('hidden');
    });
}

if (btnSubmitFeedback) {
    btnSubmitFeedback.addEventListener('click', async () => {
        const correctedGrade = correctGradeSelect ? correctGradeSelect.value : "0";
        btnSubmitFeedback.disabled = true;
        if (btnFeedbackYes) btnFeedbackYes.disabled = true;
        if (btnFeedbackNo) btnFeedbackNo.disabled = true;
        
        await submitFeedback('incorrect', correctedGrade);
        btnSubmitFeedback.disabled = false;
    });
}

// --- Functions ---
function handleFile(file) {
    if (!file.type.match('image.*')) {
        alert("Please upload an image file (JPEG/PNG)");
        return;
    }

    // Show Image immediately
    const reader = new FileReader();
    reader.onload = (e) => {
        document.getElementById('original-img').src = e.target.result;
    };
    reader.readAsDataURL(file);

    uploadImage(file);
}

async function uploadImage(file) {
    // UI State: Loading
    uploadSection.classList.add('hidden');
    resultSection.classList.add('hidden');
    loadingContainer.classList.remove('hidden');

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch(API_URL, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            const errorData = await response.json().catch(() => null);
            const detail = errorData && errorData.detail ? errorData.detail : response.statusText;
            throw new Error(`API Error (${response.status}): ${detail}`);
        }

        const data = await response.json();
        currentRequestId = data.request_id;
        currentPrediction = data.prediction;
        showResult(data);
        resetFeedbackUI();

    } catch (error) {
        console.error(error);
        alert(`Verification Failed: ${error.message}\nMake sure API is running and file is valid.`);
        resetApp();
    }
}

function showResult(data) {
    loadingContainer.classList.add('hidden');
    resultSection.classList.remove('hidden');

    // Update Text
    document.getElementById('pred-class').textContent = data.prediction;
    document.getElementById('pred-conf').textContent = data.confidence;

    // Update Heatmap
    if (data.heatmap_base64) {
        const heatmapSrc = `data:image/jpeg;base64,${data.heatmap_base64}`;
        document.getElementById('heatmap-img').src = heatmapSrc;
    } else {
        document.getElementById('heatmap-img').alt = "No Heatmap Available";
    }
}

function resetFeedbackUI() {
    if (correctedSelection) correctedSelection.classList.add('hidden');
    if (thankYouMsg) thankYouMsg.classList.add('hidden');
    if (btnFeedbackYes) btnFeedbackYes.classList.remove('active');
    if (btnFeedbackNo) btnFeedbackNo.classList.remove('active');
    if (btnFeedbackYes) btnFeedbackYes.disabled = false;
    if (btnFeedbackNo) btnFeedbackNo.disabled = false;
    if (correctGradeSelect) correctGradeSelect.value = "0";
}

function resetApp() {
    resultSection.classList.add('hidden');
    loadingContainer.classList.add('hidden');
    uploadSection.classList.remove('hidden');
    fileInput.value = '';
    currentRequestId = null;
    currentPrediction = null;
    resetFeedbackUI();
}

async function submitFeedback(feedbackType, correctedGrade) {
    if (!currentRequestId) return;
    
    try {
        const response = await fetch(FEEDBACK_URL, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                request_id: currentRequestId,
                feedback: feedbackType,
                prediction: currentPrediction,
                corrected_grade: correctedGrade
            })
        });

        if (!response.ok) {
            const errorData = await response.json().catch(() => null);
            const detail = errorData && errorData.detail ? errorData.detail : response.statusText;
            throw new Error(`API Error (${response.status}): ${detail}`);
        }

        // Show success
        if (correctedSelection) correctedSelection.classList.add('hidden');
        if (thankYouMsg) thankYouMsg.classList.remove('hidden');

    } catch (error) {
        console.error(error);
        alert(`Feedback submission failed: ${error.message}`);
        if (btnFeedbackYes) btnFeedbackYes.disabled = false;
        if (btnFeedbackNo) btnFeedbackNo.disabled = false;
        if (btnFeedbackYes) btnFeedbackYes.classList.remove('active');
        if (btnFeedbackNo) btnFeedbackNo.classList.remove('active');
    }
}

function setServerStatus(state, message) {
    if (!serverStatus || !serverStatusText) return;
    serverStatus.classList.remove('hidden', 'waking', 'ready', 'error');
    if (state === 'hidden') {
        serverStatus.classList.add('hidden');
        return;
    }
    serverStatus.classList.add(state);
    serverStatusText.textContent = message;
}

async function checkBackendHealth(attempt = 0, hadDelay = false) {
    const MAX_ATTEMPTS = 24;
    const RETRY_DELAY_MS = 5000;
    const REQUEST_TIMEOUT_MS = 10000;

    let slowTimer = null;
    let showedWaking = hadDelay;

    if (attempt === 0) {
        slowTimer = setTimeout(() => {
            showedWaking = true;
            setServerStatus('waking', 'Đang kết nối / đánh thức máy chủ AI (có thể mất 30–120s nếu server vừa ngủ)...');
        }, 1200);
    }

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    try {
        const response = await fetch(HEALTH_URL, {
            method: 'GET',
            signal: controller.signal
        });
        clearTimeout(timeoutId);
        if (slowTimer) clearTimeout(slowTimer);

        if (response.status === 403) {
            setServerStatus('error', 'Truy cập bị từ chối: Hệ thống hiện chỉ hỗ trợ tại Việt Nam.');
            return;
        }

        const data = await response.json().catch(() => null);
        if (response.ok && data && data.status === 'healthy') {
            if (showedWaking) {
                setServerStatus('ready', 'Máy chủ AI đã sẵn sàng!');
                setTimeout(() => setServerStatus('hidden', ''), 2500);
            } else {
                setServerStatus('hidden', '');
            }
            return;
        }
    } catch (err) {
        clearTimeout(timeoutId);
        if (slowTimer) clearTimeout(slowTimer);
    }

    showedWaking = true;
    if (attempt < MAX_ATTEMPTS) {
        setServerStatus('waking', 'Máy chủ AI đang khởi động, vui lòng chờ trong giây lát...');
        setTimeout(() => checkBackendHealth(attempt + 1, showedWaking), RETRY_DELAY_MS);
    } else {
        setServerStatus('error', 'Không thể kết nối máy chủ AI lúc này. Vui lòng thử tải lại trang sau.');
    }
}

if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => checkBackendHealth());
} else {
    checkBackendHealth();
}
