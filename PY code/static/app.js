const $ = id => document.getElementById(id);
const LETTERS = [...'ABCDEFGHIJKLMNOPQRSTUVWXYZ'];
const NEEDS_MOVEMENT = ['J', 'Z'];
const NEXT_MS = 1400;
const ROUND_LENGTH = 8;

const hand = (letter, weight = 'line') => {
  const h = HANDS[letter];
  return `<svg class="hand" viewBox="0 0 ${h.box.join(' ')}" aria-hidden="true"><path d="${h.fill}"/><path d="${h[weight]}"/></svg>`;
};

// The 21 points of the W hand: wrist, thumb, then index to pinky
const W_POINTS = [[24,160],[39,148],[48,120],[30,105],[10,98],[49,84],[56,48],[60,27],[63,12],[32,81],[32,41],
  [32,17],[32,0],[15,85],[8,49],[4,26],[1,10],[0,94],[0,85],[0,101],[0,115]];
const BONES = [[0,1,2,3,4], [0,5,6,7,8], [5,9,10,11,12], [9,13,14,15,16], [13,17,18,19,20], [0,17]];
const drawPoints = () => `<svg class="points" viewBox="-8 -8 80 176" aria-hidden="true">
  ${BONES.map(b => `<path d="M${b.map(i => W_POINTS[i].join(' ')).join('L')}"/>`).join('')}
  ${W_POINTS.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="3.4"/>`).join('')}</svg>`;

// J and Z are mirrored, so the fingertip writes the letter the right way around.
// "size" leaves room for the hand to move
const PATHS = {
  J: { tip: [149, 13], line: 'v88a36 36 0 0 1-72 0v-8', size: '-76 0 238 318' },
  Z: { tip: [12, 13], line: 'h92l-92 92h92', size: '-2 0 240 328' },
};
const drawingHand = (letter, moving) => {
  const { box, fill, [moving ? 'line' : 'bold']: line } = HANDS[letter];
  const { tip, line: path, size } = PATHS[letter];
  return `<svg class="hand ${moving ? 'moving' : 'still'}" viewBox="${moving ? size : `0 0 ${box.join(' ')}`}" aria-hidden="true">
    <g class="fist" style="offset-path:path('M0 0${path}')"><g transform="translate(${box[0]} 0) scale(-1 1)"><path d="${fill}"/><path d="${line}"/></g></g>
    <path class="letter" pathLength="1" d="M${tip.join(' ')}${path}"/></svg>`;
};
const sign = letter => PATHS[letter] ? drawingHand(letter, true) : hand(letter);

$('offHand').innerHTML = hand('Y');
$('step1').innerHTML = hand('W');
$('step2').innerHTML = drawPoints();
$('step3').innerHTML = hand('W', 'bold').repeat(30);
$('alphabet').innerHTML = LETTERS.map(l =>
  `<button data-letter="${l}" aria-label="${l}"><span>${PATHS[l] ? drawingHand(l) : hand(l, 'bold')}</span><b>${l} <small></small></b></button>`).join('');

let view = 'detect';
function showView() {
  view = ['practice', 'train', 'how'].includes(location.hash.slice(1)) ? location.hash.slice(1) : 'detect';
  document.body.dataset.view = view;
  document.querySelectorAll('header nav a').forEach(a => {
    if (a.hash === '#' + view) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  });
  resetHold();
  render();
  if (view === 'train') openTrain();
  else watch();
}
addEventListener('hashchange', showView);

const OFF = { camera: 'off', hand: false, frames: 0, letter: null, top: [], moving: false, move: null, capture: null };
let lastMove = 0;
let state = OFF;
let timer = null;
let closing = null;   // clears the picture once it has closed
let failed = 0;       // lost requests in a row

const showCamera = mode => { document.querySelector('.camera').dataset.camera = mode; };

function startCamera() {
  clearTimeout(closing);
  $('feed').src = '/video_feed?' + Date.now();
  showCamera('starting');
  $('cameraNote').textContent = 'Starting the camera';
  state = { ...OFF, camera: 'starting' };
  lastMove = 0;
  sent = '';
  render();
  clearTimeout(timer);
  timer = setTimeout(poll, 300);
  watch();
}

function stopCamera(note = 'The camera is off.') {
  clearTimeout(timer);
  timer = null;
  showCamera('off');
  closing = setTimeout(() => $('feed').removeAttribute('src'), 300);
  $('cameraNote').textContent = note;
  state = OFF;
  resetHold();
  render();
}

async function poll() {
  let next;
  try {
    next = await (await fetch('/state')).json();
    failed = 0;
  } catch {
    if (timer === null) return;
    if (++failed >= 5) {
      return stopCamera('The detector has stopped. Start App_Flask.py again, then reload this page.');
    }
    timer = setTimeout(poll, 400);
    return;
  }
  if (timer === null) return;
  if (next.camera === 'error') {
    return stopCamera('No camera picture. Close other apps that use the camera, then turn it on again.');
  }
  state = next;
  if (state.camera === 'on') showCamera('on');
  timer = setTimeout(poll, 120);
  render();
}

$('cameraOn').onclick = startCamera;
$('cameraOff').onclick = () => { fetch('/camera/off', { method: 'POST' }).catch(() => {}); stopCamera(); };
const target = () => view === 'practice' ? round[at]?.letter : view === 'train' ? trainLetter : null;

// Sends the settings when they change. J and Z are easier to copy in a mirror, so
// practicing them always mirrors the view
let sent = '';
function syncCamera() {
  const drawing = NEEDS_MOVEMENT.includes(target());
  $('feed').classList.toggle('mirror', settings.mirror || drawing);
  const { points, trail, left, theme, moves } = settings;
  const body = JSON.stringify({ points, trail, left, theme, moves: drawing || (view === 'detect' && moves) });
  if (body === sent) return;
  sent = body;
  fetch('/settings', { method: 'POST', body }).catch(() => { sent = ''; });
}

// Returns each finished movement only once
function newMove() {
  if (!state.move || state.move.id === lastMove) return null;
  lastMove = state.move.id;
  return state.move;
}

let word = '';
let held = null;
let heldSince = 0;
let addedAt = -Infinity;
let added = false;    // each held sign is added only once

function addLetter(letter) {
  word += letter;
  if (settings.speakLetters) say(letter);
}

const lastWord = () => word.trimEnd().split(' ').pop();
function finishWord() {
  word += ' ';
  if (settings.speakWords) say(lastWord().toLowerCase());
}

let suggestedFor = '';
async function suggestWords() {
  const start = settings.suggest && !word.endsWith(' ') ? lastWord() : '';
  if (start === suggestedFor) return;
  suggestedFor = start;
  const words = start ? await fetch('/words?start=' + start).then(r => r.json()).catch(() => []) : [];
  if (start !== suggestedFor) return;      // a newer request is on its way
  $('suggestions').innerHTML = words.map(w => `<button>${w}</button>`).join('');
}
$('suggestions').onclick = e => {
  if (e.target.tagName !== 'BUTTON') return;
  word = word.slice(0, word.length - lastWord().length) + e.target.textContent;
  finishWord();
  render();
};

function resetHold() {
  held = null;
  added = false;
  $('hold').classList.remove('run');
}

function updateHold() {
  const move = newMove();
  if (move?.letter) {
    // J starts as an I and Z as a D, so that letter may have been added just before
    const start = { J: 'I', Z: 'D' }[move.letter];
    if (word.endsWith(start) && performance.now() - addedAt < 3500) word = word.slice(0, -1);
    addLetter(move.letter);
  }
  if (NEEDS_MOVEMENT.includes(state.letter)) {
    resetHold();
    added = true;
    return;
  }
  if (state.letter !== held) {
    resetHold();
    held = state.letter;
    heldSince = performance.now();
    if (held) { void $('hold').offsetWidth; $('hold').classList.add('run'); }
  } else if (held && !added && performance.now() - heldSince >= settings.hold * 1000) {
    addLetter(held);
    added = true;
    addedAt = performance.now();
  }
}

function renderDetect() {
  updateHold();
  const best = state.top[0];
  const message = best ? '' :
    state.camera === 'off' ? 'Sign a letter to the camera' :
    state.camera === 'starting' ? 'Starting the camera' :
    state.model === false ? 'No model yet. Train one first' :
    state.frames ? 'Reading your hand' : 'Put one hand in the frame';
  setText($('message'), message);
  setText($('letter'), best ? state.letter || best.label : '');
  $('letter').classList.toggle('unsure', !state.letter);
  $('hold').hidden = !state.letter;
  $('hold').classList.toggle('moved', NEEDS_MOVEMENT.includes(state.letter));
  $('hold').lastElementChild.textContent = added ? 'Added. Now sign the next letter' : 'Hold still to add this letter';
  $('topBox').hidden = !best;
  if ($('top').children.length !== state.top.length) $('top').innerHTML = '<li><b></b><i></i><span></span></li>'.repeat(state.top.length);
  state.top.forEach((t, i) => {
    const [label, bar, percent] = $('top').children[i].children;
    label.textContent = t.label;
    bar.style.transform = `scaleX(${t.confidence.toFixed(3)})`;
    percent.textContent = `${(t.confidence * 100).toFixed(1)}%`;
  });
  if ($('word').textContent !== word) {
    $('word').textContent = word;
    $('word').scrollLeft = 1e6;       // keeps the newest letters in view
  }
  suggestWords();
  $('suggestions').hidden = !settings.suggest;
  $('speak').hidden = !settings.speakLetters && !settings.speakWords;
  $('speak').disabled = !word.trim();
  $('space').disabled = !word || word.endsWith(' ');
  $('erase').disabled = $('clear').disabled = !word;
}

const setText = (el, text) => {
  if (el.textContent === text) return;
  el.textContent = text;
  // Lines up letters with slanted or round left edges
  if (!el.classList.contains('glyph')) return;
  el.classList.toggle('open', /^[AJTVWXYZ\d]/.test(text));
  el.classList.toggle('round', /^[CGOQS]/.test(text));
};
$('space').onclick = () => { finishWord(); render(); };
$('speak').onclick = () => say(word.trim().toLowerCase());
$('erase').onclick = () => { word = word.slice(0, -1); render(); };
$('clear').onclick = () => { word = ''; render(); };

let round = [];
let at = 0;
let moving = null;    // timer to the next letter

function newRound(first) {
  clearTimeout(moving);
  moving = null;
  const rest = LETTERS.filter(l => l !== first && (settings.moves || !NEEDS_MOVEMENT.includes(l))).sort(() => Math.random() - .5);
  round = (first ? [first, ...rest] : rest).slice(0, ROUND_LENGTH).map(letter => ({ letter, result: null }));
  at = 0;
  render();
}

function finishLetter(result) {
  if (at >= round.length || round[at].result) return;
  round[at].result = result;
  const next = () => { moving = null; at++; render(); };
  if (result === 'matched') moving = setTimeout(next, NEXT_MS);
  else next();
}

function renderPractice() {
  const now = round[at];
  const drawn = now && NEEDS_MOVEMENT.includes(now.letter);
  const move = newMove();
  if (move && drawn && !now.result) {
    now.score = Math.round(move.paths[now.letter] * 100);
    now.read = move.letter;
    if (move.letter === now.letter) finishLetter('matched');
  }
  if (now && !drawn && state.letter === now.letter) finishLetter('matched');
  const done = !now;
  const matched = round.filter(r => r.result === 'matched').length;
  const best = state.top[0];
  setText($('target'), done ? `${matched}/${round.length}` : now.letter);
  const shown = done ? '' : now.letter;
  if ($('targetHand').dataset.letter !== shown) {
    $('targetHand').dataset.letter = shown;
    $('targetHand').innerHTML = shown && sign(shown);
  }
  setText($('practiceMessage'),
    done ? 'Letters matched this round' :
    now.result === 'matched' ? 'That matches' + (drawn ? `. Path ${now.score}%` : '') :
    state.camera === 'off' ? 'Turn on the camera to practice' :
    drawn && state.moving ? 'Keep drawing, then stop' :
    drawn && now.score >= 60 ? `Good path, ${now.score}%. Check the hand shape` :
    drawn && now.score >= 0 ? `Path ${now.score}% like ${now.letter}. Try again` :
    drawn ? `Hold the sign, then draw the ${now.letter}` :
    state.model === false ? 'No model yet. Train one first' :
    !best ? 'Copy this sign' :
    best.label === now.letter ? 'Almost, hold it still' : `That looks like ${best.label}`);
  document.querySelector('.practice').classList.toggle('matched', !done && now.result === 'matched');
  $('round').innerHTML = round.map((r, i) =>
    `<li class="${i === at ? 'now' : r.result || 'todo'}">${r.letter}</li>`).join('');
  $('skip').disabled = done || !!now.result;
}

$('skip').onclick = () => finishLetter('skipped');
$('restart').onclick = () => newRound();
$('alphabet').onclick = e => {
  const button = e.target.closest('button');
  if (!button) return;
  if (view === 'train') return chooseLetter(button.dataset.letter).then(render);
  newRound(button.dataset.letter);
  location.hash = 'practice';
};

function render() {
  if (view === 'detect') renderDetect();
  if (view === 'practice') renderPractice();
  if (view === 'train') renderTrain();
  const on = target() || (view === 'detect' ? state.letter : null);
  document.querySelectorAll('#alphabet button').forEach(b => b.classList.toggle('on', b.dataset.letter === on));
  syncCamera();
}
