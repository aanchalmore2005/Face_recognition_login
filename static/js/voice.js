let _femaleVoice = null;
let _voicesLoaded = false;

function getFemaleVoice() {
    const voices = window.speechSynthesis.getVoices();
    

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
    
    
    for (const name of femaleNames) {
        const found = voices.find(v => 
            v.name.toLowerCase().includes(name.toLowerCase())
        );
        if (found) {
            console.log('Female voice found:', found.name);
            return found;
        }
    }
    
    console.log('No female voice found, using default');
    return voices.length > 0 ? voices[0] : null;
}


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

function speakText(text, callback = null) {
    if (!('speechSynthesis' in window)) {
        if (callback) callback();
        return;
    }
    
   
    window.speechSynthesis.cancel();
    
    const utterance = new SpeechSynthesisUtterance(text);
    
   
    if (_femaleVoice) {
        utterance.voice = _femaleVoice;
    }
    
    utterance.lang = 'en-US';
    utterance.rate = 0.85;
    utterance.pitch = 1.2; 
    
    if (callback) {
        utterance.onend = callback;
    }
    
    window.speechSynthesis.speak(utterance);
}


function speakSuccess(name) {
    speakText(`Hello ${name}, authentication successful.`);
}

function speakHelp() {
    speakText('How can I help you?');
}


function speakFailure() {
    speakText('Sorry, authentication failed.');
}


document.addEventListener('DOMContentLoaded', function() {
    loadVoices().then(() => {
        console.log('Voice system ready');
    });
});


window.addEventListener('load', function() {
    setTimeout(() => {
        if (!_femaleVoice) {
            loadVoices().then(() => {
                console.log('Voice system ready (delayed)');
            });
        }
    }, 500);
});