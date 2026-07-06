// ============================================
// VOICE UTILITY - Female Voice Only
// ============================================

// Use a unique name to avoid conflicts
let _femaleVoice = null;
let _voicesLoaded = false;

// Get female voice only
function getFemaleVoice() {
    const voices = window.speechSynthesis.getVoices();
    
    // Priority order for female voices (Windows, Mac, Chrome)
    const femaleNames = [
        'samantha',
        'zira',
        'google uk english female',
        'google us english female',
        'microsoft zira',
        'microsoft hazel',
        'female',
        'woman',
        'girl'
    ];
    
    // Try to find female voice
    for (const name of femaleNames) {
        const found = voices.find(v => 
            v.name.toLowerCase().includes(name.toLowerCase())
        );
        if (found) {
            console.log('Female voice found:', found.name);
            return found;
        }
    }
    
    // If no female voice found, return first voice (fallback)
    console.log('No female voice found, using default');
    return voices.length > 0 ? voices[0] : null;
}

// Load voices
function loadVoices() {
    return new Promise((resolve) => {
        if (window.speechSynthesis.getVoices().length > 0) {
            _femaleVoice = getFemaleVoice();
            _voicesLoaded = true;
            resolve(_femaleVoice);
        } else {
            window.speechSynthesis.onvoiceschanged = function() {
                _femaleVoice = getFemaleVoice();
                _voicesLoaded = true;
                resolve(_femaleVoice);
            };
        }
    });
}

// Speak with female voice
function speakText(text, callback = null) {
    if (!('speechSynthesis' in window)) {
        if (callback) callback();
        return;
    }
    
    // Cancel any ongoing speech
    window.speechSynthesis.cancel();
    
    const utterance = new SpeechSynthesisUtterance(text);
    
    // Force female voice if available
    if (_femaleVoice) {
        utterance.voice = _femaleVoice;
    }
    
    utterance.lang = 'en-US';
    utterance.rate = 0.85;
    utterance.pitch = 1.2; // Higher pitch for female voice
    
    if (callback) {
        utterance.onend = callback;
    }
    
    window.speechSynthesis.speak(utterance);
}

// Speak: "Hello [Name], authentication successful"
function speakSuccess(name) {
    speakText(`Hello ${name}, authentication successful.`);
}

// Speak: "How can I help you?"
function speakHelp() {
    speakText('How can I help you?');
}

// Speak: "Sorry, authentication failed"
function speakFailure() {
    speakText('Sorry, authentication failed.');
}

// Initialize voices on page load
document.addEventListener('DOMContentLoaded', function() {
    loadVoices().then(() => {
        console.log('Voice system ready');
    });
});

// Also load voices when the page is fully loaded
window.addEventListener('load', function() {
    setTimeout(() => {
        if (!_femaleVoice) {
            loadVoices().then(() => {
                console.log('Voice system ready (delayed)');
            });
        }
    }, 500);
});