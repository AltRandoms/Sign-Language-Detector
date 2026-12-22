// The Train page

const ENOUGH = 10;            // samples a letter needs
let trainLetter = 'A';
let counts = {};
let lastTaken = 0;
let removed = null;           // for Undo
let trainingTimer = null;

const send = (url, body) => fetch(url, { method: 'POST', body: body && JSON.stringify(body) });
const moves = () => NEEDS_MOVEMENT.includes(trainLetter);
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

// Tells the camera which letter to check
function watch(on = false) {
  lastTaken = 0;
  if (state.camera !== 'off') send('/capture', view === 'train' ? { letter: trainLetter, on } : {}).catch(() => {});
}

async function loadCounts() {
  counts = await (await fetch('/samples')).json();
  document.querySelectorAll('#alphabet button').forEach(b => {
    const n = counts[b.dataset.letter];
    b.querySelector('small').textContent = n ?? '';
    b.classList.toggle('few', n < ENOUGH && !NEEDS_MOVEMENT.includes(b.dataset.letter));
  });
}

async function chooseLetter(letter) {
  trainLetter = letter;
  removed = null;
  $('addPhotos').hidden = moves();   // photos can't show movement
  watch();
  $('photos').scrollTop = 0;
  showSamples(await fetch(`/samples/${letter}`));
}

const WHY = { 'no hand': 'No hand found, so this one is not used', new: 'Will be read when the model is retrained' };

async function showSamples(response) {
  const letter = new URL(response.url).pathname.split('/')[2];
  if (!response.ok || letter !== trainLetter) return;
  const { samples, failed } = await response.json();
  $('photoTitle').textContent = plural(samples.length, 'sample') + ` of ${letter}`;
  $('photos').innerHTML = samples.map(s => `<li class="${s.status === 'used' ? '' : 'unused'}" title="${WHY[s.status] || ''}">
    ${s.photo ? `<img src="/samples/${letter}/${s.number}.png" alt="Sample ${s.number} of ${letter}" loading="lazy">` : s.trail ? trailPicture(s.trail) : pointsPicture(s.points)}
    <button data-number="${s.number}" aria-label="Remove sample ${s.number}">&times;</button></li>`).join('');
  $('undo').hidden = !removed;
  setText($('photoNote'), failed.length ? 'Not added: ' + failed.join(', ') :
    removed ? 'Sample removed.' :
    moves() && samples.length < ENOUGH ? `${letter} is learned from built-in examples. Your own recordings make it more accurate.` :
    samples.length < ENOUGH ? `Add at least ${ENOUGH - samples.length} more to train this letter.` : '');
  loadCounts();
}

const pointsPicture = p => `<svg class="points" viewBox="0 0 300 360" role="img" aria-label="Hand points">${BONES.map(b =>
  `<path d="M${b.map(i => p[i].join(' ')).join('L')}"/>`).join('')}</svg>`;

const trailPicture = t => `<svg class="points" viewBox="-90 -90 180 180" role="img" aria-label="Drawn path"><path d="M${t.map(p => p.join(' ')).join('L')}"/></svg>`;

$('photos').onclick = async e => {
  const button = e.target.closest('button');
  if (!button) return;
  removed = button.dataset.number;
  showSamples(await send(`/samples/${trainLetter}/${removed}/remove`));
};
$('undo').onclick = async () => {
  const number = removed;
  removed = null;
  showSamples(await send(`/samples/${trainLetter}/${number}/restore`));
};

$('addPhotos').onclick = () => $('files').click();
$('files').onchange = async () => {
  const form = new FormData();
  for (const file of $('files').files) form.append('photos', file);
  $('files').value = '';
  removed = null;
  $('addPhotos').disabled = true;
  setText($('photoNote'), 'Reading the photos');
  try {
    showSamples(await fetch(`/samples/${trainLetter}`, { method: 'POST', body: form }));
  } catch {
    setText($('photoNote'), 'The photos could not be added. Try fewer at a time.');
  }
  $('addPhotos').disabled = false;
};

$('capture').onclick = () => {
  if (state.camera === 'off') return startCamera();
  watch(!state.capture?.on);
};

function renderTrain() {
  const c = state.capture?.letter === trainLetter ? state.capture : null;
  if ($('trainHand').dataset.letter !== trainLetter) {
    $('trainHand').dataset.letter = trainLetter;
    $('trainHand').innerHTML = sign(trainLetter);
    setText($('trainLetter'), trainLetter);
  }
  const finished = c && !c.on && c.taken > 0;
  setText($('trainMessage'),
    state.camera === 'off' ? 'Turn on the camera to add samples' :
    !c ? 'Starting the camera' :
    finished ? moves() ? `${plural(c.taken, 'movement')} recorded` : `${plural(c.taken, 'photo')} taken` : c.note);
  $('ready').hidden = !c?.on;
  $('ready').firstElementChild.style.transform = `scaleX(${c?.ready || 0})`;
  setText($('ready').lastElementChild, c?.on ? `${c.taken} of ${c.goal} ${moves() ? 'movements' : 'photos'}` : '');
  setText($('capture'), state.camera === 'off' ? 'Turn on camera' : c?.on ? 'Stop' : (moves() ? 'Record ' : 'Take ') + (finished ? '10 more' : moves() ? '10 movements' : '10 photos'));
  $('capture').disabled = state.camera !== 'off' && !c;
  if (c && c.taken > lastTaken) {
    lastTaken = c.taken;
    removed = null;
    fetch(`/samples/${trainLetter}`).then(showSamples);
  }
}

const percent = n => (n * 100).toFixed(n === 1 ? 0 : 1) + '%';

function showTraining(t) {
  $('retrain').hidden = t.running;
  $('stopTraining').hidden = $('progress').hidden = !t.running;
  $('progress').firstElementChild.style.transform = `scaleX(${t.step / t.total || 0})`;
  let note = 'Learns from the samples of every letter. Takes a minute or two.';
  if (t.running) note = t.step ? `Round ${t.step} of ${t.total}` : t.message;
  else if (t.stopped) note = t.message + '.';
  else if (t.error) note = `Training did not finish: ${t.error}`;
  else if (t.result) {
    const { new: now, current, saved } = t.result;
    note = `${t.message}. It got ${percent((saved ? now : current).held)} of ${now.tested} test samples right`
      + (current ? `, the ${saved ? 'old' : 'new'} one ${percent((saved ? current : now).held)}.` : '.')
      + (saved && now.mixed.length ? ` Mixed up: ${now.mixed.join(', ')}.` : '');
  }
  setText($('trainingNote'), note);
}

async function followTraining(url, method = 'GET') {
  clearTimeout(trainingTimer);
  try {
    const t = await (await fetch(url, { method })).json();
    showTraining(t);
    if (t.running) trainingTimer = setTimeout(followTraining, 700, '/training');
    else if (t.result) loadCounts();
  } catch {
    trainingTimer = setTimeout(followTraining, 2000, '/training');
  }
}
$('retrain').onclick = () => followTraining('/training/start', 'POST');
$('stopTraining').onclick = () => followTraining('/training/stop', 'POST');

function openTrain() {
  chooseLetter(trainLetter);
  followTraining('/training');
}
