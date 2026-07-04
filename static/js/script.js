// ============================================
// SECUREATM - Professional Banking Interface
// ============================================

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

function isValidPin(pin) {
    return /^\d{4}$/.test(pin);
}

function logout() {
    if (!confirm('Are you sure you want to logout?')) return;
    fetch('/api/auth/logout', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' }
    })
    .then(() => { window.location.href = '/'; })
    .catch(() => { window.location.href = '/'; });
}

function updateMetrics() {
    fetch('/api/system/metrics')
    .then(response => response.json())
    .then(data => {
        document.getElementById('metricAccuracy').textContent = data.accuracy;
        document.getElementById('metricFAR').textContent = data.far;
        document.getElementById('metricFRR').textContent = data.frr;
        document.getElementById('metricThreshold').textContent = data.threshold;
    })
    .catch(() => {});
}

setInterval(updateMetrics, 30000);