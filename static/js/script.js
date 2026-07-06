// ============================================
// SECUREATM - Professional Banking Interface
// ============================================

// Toast Notification
function showToast(message, type = 'success') {
    let container = document.querySelector('.toast-container');
    if (!container) {
        container = document.createElement('div');
        container.className = 'toast-container';
        document.body.appendChild(container);
    }
    
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    const icons = { success: 'fa-check-circle', error: 'fa-exclamation-circle', info: 'fa-info-circle' };
    
    toast.innerHTML = `
        <span class="toast-icon"><i class="fas ${icons[type] || icons.info}"></i></span>
        <span>${message}</span>
        <button class="toast-close" onclick="this.parentElement.remove()">×</button>
    `;
    container.appendChild(toast);
    
    setTimeout(() => {
        if (toast.parentElement) {
            toast.style.opacity = '0';
            toast.style.transform = 'translateX(20px)';
            toast.style.transition = 'all 0.2s ease';
            setTimeout(() => {
                if (toast.parentElement) toast.remove();
            }, 250);
        }
    }, 3500);
}

// Text-to-Speech
function speakText(text) {
    if ('speechSynthesis' in window) {
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.lang = 'en-US';
        utterance.rate = 0.9;
        utterance.pitch = 1;
        window.speechSynthesis.speak(utterance);
    }
}

// Validate PIN
function isValidPin(pin) {
    return /^\d{4}$/.test(pin);
}

// Logout
function logout() {
    if (!confirm('Are you sure you want to logout?')) return;
    fetch('/api/auth/logout', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' }
    })
    .then(() => { window.location.href = '/'; })
    .catch(() => { window.location.href = '/'; });
}

// Update Metrics
function updateMetrics() {
    fetch('/api/system/metrics')
    .then(response => response.json())
    .then(data => {
        const elements = {
            metricAccuracy: data.accuracy,
            metricFAR: data.far,
            metricFRR: data.frr,
            metricThreshold: data.threshold
        };
        Object.entries(elements).forEach(([id, value]) => {
            const el = document.getElementById(id);
            if (el) el.textContent = value;
        });
    })
    .catch(() => {});
}

setInterval(updateMetrics, 30000);

// Keyboard Shortcuts
document.addEventListener('keydown', function(e) {
    if (e.key === 'l' || e.key === 'L') {
        const loginBtn = document.getElementById('loginBtn');
        if (loginBtn && !loginBtn.disabled) {
            loginBtn.click();
        }
    }
    
    if (e.key === 'q' || e.key === 'Q') {
        const logoutBtn = document.querySelector('[onclick="logout()"]');
        if (logoutBtn) logoutBtn.click();
    }
});

console.log('🏦 SecureATM Face Recognition System Loaded');
console.log('📋 Shortcuts: [L] Login | [Q] Logout');