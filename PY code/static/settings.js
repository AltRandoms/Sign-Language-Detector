// Settings, saved in the browser. Loaded in the head so the theme never flashes

const DEFAULTS = {
  points: true, trail: true, mirror: false, left: false,          // camera
  moves: true, hold: 1.3, suggest: false,                         // spelling
  speakLetters: false, speakWords: false, voice: '', rate: 1,     // speech
  theme: 'dark', large: false, contrast: false, still: false,     // display
};
const settings = { ...DEFAULTS };
try {
  Object.assign(settings, JSON.parse(localStorage.getItem('settings') || '{}'));
} catch {}

function applyLook() {
  const root = document.documentElement;
  root.dataset.theme = settings.theme;
  for (const name of ['large', 'contrast', 'still', 'left']) root.toggleAttribute('data-' + name, settings[name]);
  // Makes room for the extra buttons under the letter
  root.toggleAttribute('data-tools', settings.suggest || settings.speakLetters || settings.speakWords || settings.large);
  root.style.setProperty('--hold', settings.hold + 's');
}
applyLook();

function change(name, value) {
  settings[name] = value;
  try { localStorage.setItem('settings', JSON.stringify(settings)); } catch {}
  applyLook();
  showSettings();
  render();
}

function showSettings() {
  document.querySelectorAll('#settings [name]').forEach(el => {
    if (el.name === 'dark') el.checked = settings.theme === 'dark';
    else if (el.type === 'checkbox') el.checked = settings[el.name];
    else el.value = settings[el.name];
  });
  $('holdValue').textContent = `${settings.hold.toFixed(1)} s`;
  $('rateValue').textContent = `${settings.rate.toFixed(1)}x`;
  $('theme').setAttribute('aria-checked', settings.theme === 'dark');
}

function startSettings() {
  const panel = $('settings');
  const tabs = [...panel.querySelectorAll('[role="tab"]')];
  const openTab = tab => {
    tabs.forEach(t => {
      t.ariaSelected = String(t === tab);
      t.tabIndex = t === tab ? 0 : -1;
      $(t.getAttribute('aria-controls')).hidden = t !== tab;
    });
    tab.parentElement.style.setProperty('--at', tabs.indexOf(tab));
    tab.focus();
  };
  tabs.forEach((tab, i) => {
    tab.onclick = () => openTab(tab);
    tab.onkeydown = e => {
      const step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
      if (!step) return;
      e.preventDefault();
      openTab(tabs[(i + step + tabs.length) % tabs.length]);
    };
  });
  $('openSettings').onclick = () => { panel.showModal(); tabs.find(t => t.ariaSelected === 'true').focus(); };
  $('closeSettings').onclick = () => panel.close();
  panel.onclick = e => { if (e.target === panel) panel.close(); };   // clicked outside
  panel.oninput = ({ target: el }) => el.name === 'dark' ? change('theme', el.checked ? 'dark' : 'light') :
    change(el.name, el.type === 'checkbox' ? el.checked : el.type === 'range' ? Number(el.value) : el.value);
  $('resetSettings').onclick = () => { Object.assign(settings, DEFAULTS); change('theme', DEFAULTS.theme); };
  $('theme').onclick = () => change('theme', settings.theme === 'dark' ? 'light' : 'dark');
  $('hearVoice').onclick = () => say('This is how words will sound.');
  if (window.speechSynthesis) {
    speechSynthesis.addEventListener('voiceschanged', listVoices);
    listVoices();
  }
  showSettings();
}

// Only voices on this computer, so words are never sent online
const voices = () => (window.speechSynthesis?.getVoices() || []).filter(v => v.localService && /^(en|es)/.test(v.lang));

function listVoices() {
  const found = voices();
  const select = document.querySelector('#settings [name="voice"]');
  select.replaceChildren(new Option('Automatic', ''), ...found.map(v => new Option(v.name.replace(/^Microsoft | - .*$/g, ''), v.voiceURI)));
  $('noVoice').hidden = found.length > 0;
  $('hearVoice').disabled = !found.length;
  showSettings();
}

function say(text) {
  const found = voices();
  if (!text || !found.length) return;
  const speech = new SpeechSynthesisUtterance(text);
  speech.voice = found.find(v => v.voiceURI === settings.voice) || found.find(v => v.lang.startsWith('en')) || found[0];
  speech.lang = speech.voice.lang;
  speech.rate = settings.rate;
  speechSynthesis.cancel();
  speechSynthesis.speak(speech);
}
