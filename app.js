'use strict';

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const motionPreference = matchMedia('(prefers-reduced-motion: reduce)');

function setButtonIcon(button, icon, label) {
  $('use', button).setAttribute('href', '#' + icon);
  button.setAttribute('aria-label', label);
  button.title = label;
}

// Buffer the selected short clip so scrubbing also works on static servers
// without HTTP byte ranges. Local files are already seekable.
function createClipLoader(video) {
  let current;
  let ready;
  let controller;
  let objectURL;
  return function load(url) {
    if (current === url) return ready;
    current = url;
    controller?.abort();
    video.pause();
    video.removeAttribute('src');
    video.load();
    if (objectURL) URL.revokeObjectURL(objectURL);
    objectURL = null;
    if (!url || new URL(url, document.baseURI).protocol === 'file:') {
      if (url) video.src = url;
      ready = Promise.resolve(Boolean(url));
      return ready;
    }
    controller = new AbortController();
    const { signal } = controller;
    ready = fetch(url, { signal }).then(async response => {
      if (!response.ok) throw new Error('Video unavailable');
      const bytes = await response.blob();
      if (signal.aborted) return false;
      objectURL = URL.createObjectURL(bytes);
      video.src = objectURL;
      return true;
    }).catch(() => {
      if (signal.aborted) return false;
      video.src = url;
      return true;
    });
    return ready;
  };
}

function setupNavigation() {
  const themeButton = $('.theme-toggle');
  const systemTheme = matchMedia('(prefers-color-scheme: dark)');
  const menu = $('.menu-toggle');
  const nav = $('#site-nav');
  const links = $$('a', nav);
  const sections = links.map(link => $(link.hash));

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    const label = theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme';
    themeButton.setAttribute('aria-label', label);
    themeButton.title = label;
    $('meta[name="theme-color"]').content = theme === 'dark' ? '#15121c' : '#fbf9ff';
  }
  applyTheme(document.documentElement.dataset.theme);
  themeButton.addEventListener('click', () => {
    const theme = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
    applyTheme(theme);
    try { localStorage.setItem('codance-theme', theme); } catch {}
  });
  systemTheme.addEventListener('change', () => {
    let saved;
    try { saved = localStorage.getItem('codance-theme'); } catch {}
    if (!saved) applyTheme(systemTheme.matches ? 'dark' : 'light');
  });

  function setMenu(open) {
    nav.classList.toggle('is-open', open);
    menu.setAttribute('aria-expanded', String(open));
    setButtonIcon(menu, open ? 'i-close' : 'i-menu', open ? 'Close navigation' : 'Open navigation');
  }
  menu.addEventListener('click', () => setMenu(!nav.classList.contains('is-open')));
  document.addEventListener('click', event => {
    if (nav.classList.contains('is-open') && !menu.contains(event.target)) setMenu(false);
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && nav.classList.contains('is-open')) {
      setMenu(false);
      menu.focus();
    }
  });
  matchMedia('(max-width: 740px)').addEventListener('change', () => setMenu(false));

  function updateSection() {
    const marker = $('.site-header').offsetHeight + 45;
    let active = sections.filter(section => section.getBoundingClientRect().top <= marker).pop();
    if (window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2) {
      active = sections.at(-1);
    }
    links.forEach((link, index) => {
      if (sections[index] === active) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }
  window.addEventListener('scroll', updateSection, { passive: true });
  window.addEventListener('resize', updateSection);
  updateSection();
}

function setupGallery() {
  const track = $('#gallery-track');
  const cards = $$('.clip', track);
  const pager = $('.gallery-pager');
  const previous = $('.gallery-prev');
  const next = $('.gallery-next');
  const toggle = $('.preview-toggle');
  const dialog = $('#clip-dialog');
  const player = $('#dialog-video');
  const loadPlayer = createClipLoader(player);
  const visible = new Set();
  let previewsOn = !motionPreference.matches && !navigator.connection?.saveData;
  let selected = 0;

  function updatePreviews() {
    setButtonIcon(toggle, previewsOn ? 'i-pause' : 'i-play', previewsOn ? 'Pause gallery previews' : 'Play gallery previews');
    cards.forEach(card => {
      const video = $('video', card);
      if (!previewsOn || !visible.has(card) || dialog.open || document.hidden) {
        video.pause();
        return;
      }
      if (!video.hasAttribute('src')) video.src = $('a', card).href;
      if (video.paused) video.play().catch(() => {});
    });
  }
  const visibility = new IntersectionObserver(entries => {
    entries.forEach(entry => {
      if (entry.intersectionRatio >= .4) visible.add(entry.target);
      else visible.delete(entry.target);
    });
    updatePreviews();
  }, { threshold: [0, .4] });
  cards.forEach(card => visibility.observe(card));
  toggle.addEventListener('click', () => { previewsOn = !previewsOn; updatePreviews(); });
  motionPreference.addEventListener('change', () => { previewsOn = !motionPreference.matches; updatePreviews(); });
  document.addEventListener('visibilitychange', updatePreviews);

  function galleryPosition() {
    const stride = cards[0].getBoundingClientRect().width + parseFloat(getComputedStyle(track).columnGap);
    const count = Math.min(cards.length, Math.max(1, Math.round(track.clientWidth / stride)));
    const start = Math.max(0, Math.min(cards.length - count, Math.round(track.scrollLeft / stride)));
    return { start, count, stride };
  }
  function updateCount() {
    const { start, count } = galleryPosition();
    pager.hidden = count === cards.length;
    const pad = value => String(value).padStart(2, '0');
    const range = count > 1 ? pad(start + 1) + '–' + pad(start + count) : pad(start + 1);
    $('.gallery-count').textContent = range + ' / ' + pad(cards.length);
    previous.disabled = start === 0;
    next.disabled = start + count >= cards.length;
  }
  function pageGallery(direction) {
    const { start, count, stride } = galleryPosition();
    const target = Math.max(0, Math.min(cards.length - count, start + direction * count));
    track.scrollTo({ left: target * stride, behavior: motionPreference.matches ? 'instant' : 'smooth' });
  }
  previous.addEventListener('click', () => pageGallery(-1));
  next.addEventListener('click', () => pageGallery(1));
  track.addEventListener('scroll', updateCount, { passive: true });
  new ResizeObserver(updateCount).observe(track);
  $('.gallery-controls').hidden = false;
  updateCount();

  function showClip(index) {
    selected = (index + cards.length) % cards.length;
    const card = cards[selected];
    const title = $('h3', card).textContent;
    $('#dialog-title').textContent = title;
    $('#dialog-dataset').textContent = $('.clip-dataset', card).textContent;
    $('#dialog-prompt').textContent = card.dataset.prompt;
    player.setAttribute('aria-label', title);
    player.poster = $('video', card).poster;
    if (!dialog.open) dialog.showModal();
    updatePreviews();
    loadPlayer($('a', card).href).then(ready => {
      if (ready && dialog.open) player.play().catch(() => {});
    });
  }
  cards.forEach((card, index) => $('a', card).addEventListener('click', event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || !dialog.showModal) return;
    event.preventDefault();
    showClip(index);
  }));
  $('#dialog-prev').addEventListener('click', () => showClip(selected - 1));
  $('#dialog-next').addEventListener('click', () => showClip(selected + 1));
  $('#dialog-close').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', event => {
    if (event.target !== dialog) return;
    const box = dialog.getBoundingClientRect();
    if (event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom) dialog.close();
  });
  dialog.addEventListener('close', () => {
    loadPlayer('');
    updatePreviews();
  });
}

function setupComparisons() {
  const frame = $('#pair-frame');
  const video = $('#pair-video');
  const canvas = $('#pair-canvas');
  const context = canvas.getContext('2d');
  if (!context) return;
  const divider = $('#wipe-range');
  const play = $('#pair-play');
  const view = $('#pair-view');
  const time = $('#pair-time');
  const clock = $('#pair-clock');
  const cases = $$('.case-option');
  const extra = $('#case-extra');
  const loadPair = createClipLoader(video);
  let activePair = cases[0].href;
  let shouldPlay = false;
  let poster;
  let pendingSeek = null;
  let frameRequest = null;
  let sideBySide = false;

  // The left and right halves of a single encoded frame share one playback clock.
  function draw() {
    if (sideBySide) return;
    const live = video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA;
    const source = live ? video : poster;
    if (!source || (!live && !source.naturalWidth)) return;
    const half = (live ? video.videoWidth : source.naturalWidth) / 2;
    const height = live ? video.videoHeight : source.naturalHeight;
    const fraction = Number(divider.value) / 100;
    context.drawImage(source, half, 0, half, height, 0, 0, canvas.width, canvas.height);
    if (fraction > 0) {
      context.drawImage(source, 0, 0, half * fraction, height, 0, 0, canvas.width * fraction, canvas.height);
    }
  }
  function updateTime() {
    const duration = Number.isFinite(video.duration) ? video.duration : 5;
    const now = pendingSeek ?? video.currentTime;
    time.max = String(duration);
    time.value = String(now);
    const timestamp = seconds => '0:' + String(Math.floor(seconds)).padStart(2, '0');
    clock.textContent = timestamp(now) + ' / ' + timestamp(Math.round(duration));
  }
  function stopDrawing() {
    if (frameRequest === null) return;
    if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(frameRequest);
    else cancelAnimationFrame(frameRequest);
    frameRequest = null;
  }
  function scheduleDraw() {
    if (frameRequest !== null || video.paused || sideBySide) return;
    const tick = () => { frameRequest = null; draw(); scheduleDraw(); };
    frameRequest = video.requestVideoFrameCallback ? video.requestVideoFrameCallback(tick) : requestAnimationFrame(tick);
  }
  function setView() {
    frame.dataset.view = sideBySide ? 'side' : 'wipe';
    view.setAttribute('aria-pressed', String(sideBySide));
    canvas.hidden = sideBySide;
    $('.wipe-overlay').hidden = sideBySide;
    stopDrawing();
    draw();
    scheduleDraw();
  }
  function usePoster(url) {
    const image = new Image();
    poster = image;
    image.addEventListener('load', () => { if (poster === image) draw(); });
    image.src = url;
  }
  function updatePlayButton() {
    setButtonIcon(play, shouldPlay ? 'i-pause' : 'i-play', shouldPlay ? 'Pause comparison' : 'Play comparison');
  }
  function pausePair() {
    shouldPlay = false;
    video.pause();
    updatePlayButton();
  }
  function playPair() {
    shouldPlay = true;
    updatePlayButton();
    const url = activePair;
    loadPair(url).then(ready => {
      if (ready && shouldPlay && url === activePair) {
        video.play().catch(() => { if (url === activePair) pausePair(); });
      }
    });
  }
  function selectCase(option) {
    if (option.hasAttribute('aria-current')) return;
    stopDrawing();
    pendingSeek = null;
    cases.forEach(item => item.removeAttribute('aria-current'));
    option.setAttribute('aria-current', 'true');
    video.poster = $('img', option).src;
    video.preload = 'none';
    activePair = option.href;
    loadPair(activePair);
    context.clearRect(0, 0, canvas.width, canvas.height);
    usePoster(video.poster);
    video.setAttribute('aria-label', 'Cosmos3-Nano and CoDance on ' + $('strong', option).textContent);
    $('#case-observation').textContent = option.dataset.observation;
    extra.href = 'assets/media/' + option.dataset.extra + '.mp4';
    updateTime();
    updatePlayButton();
    if (shouldPlay) playPair();
  }

  video.controls = false;
  video.loop = true;
  $('.player-bar').hidden = false;
  usePoster(video.poster);
  setView();
  cases.forEach(option => option.addEventListener('click', event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    selectCase(option);
  }));
  play.addEventListener('click', () => { if (shouldPlay) pausePair(); else playPair(); });
  view.addEventListener('click', () => { sideBySide = !sideBySide; setView(); });
  divider.addEventListener('input', () => {
    frame.style.setProperty('--split', divider.value + '%');
    draw();
  });
  time.addEventListener('input', () => {
    pendingSeek = Number(time.value);
    const url = activePair;
    loadPair(url).then(ready => {
      if (!ready || url !== activePair || pendingSeek === null) return;
      if (video.readyState >= HTMLMediaElement.HAVE_METADATA) {
        video.currentTime = pendingSeek;
        pendingSeek = null;
        return;
      }
      if (video.preload !== 'auto') { video.preload = 'auto'; video.load(); }
    });
    updateTime();
  });
  video.addEventListener('loadedmetadata', () => {
    if (pendingSeek !== null) { video.currentTime = pendingSeek; pendingSeek = null; }
    updateTime();
  });
  video.addEventListener('loadeddata', draw);
  video.addEventListener('seeked', () => { draw(); updateTime(); });
  video.addEventListener('timeupdate', updateTime);
  video.addEventListener('play', () => { updatePlayButton(); scheduleDraw(); });
  video.addEventListener('pause', () => { stopDrawing(); updatePlayButton(); draw(); });
  new IntersectionObserver(([entry]) => { if (!entry.isIntersecting) pausePair(); }).observe(frame);
  document.addEventListener('visibilitychange', () => { if (document.hidden) pausePair(); });
}

function setupBenchmarks() {
  const tablist = $('.benchmark-tabs');
  const tabs = $$('[role="tab"]', tablist);
  const panels = tabs.map(tab => document.getElementById(tab.getAttribute('aria-controls')));

  function select(index) {
    tabs.forEach((tab, i) => {
      const active = i === index;
      tab.setAttribute('aria-selected', String(active));
      tab.tabIndex = active ? 0 : -1;
      panels[i].hidden = !active;
    });
  }
  tabs.forEach((tab, index) => {
    panels[index].setAttribute('role', 'tabpanel');
    panels[index].setAttribute('aria-labelledby', tab.id);
    panels[index].tabIndex = 0;
    tab.addEventListener('click', () => select(index));
  });
  tablist.addEventListener('keydown', event => {
    const current = tabs.indexOf(event.target);
    const positions = {
      ArrowRight: (current + 1) % tabs.length,
      ArrowLeft: (current + tabs.length - 1) % tabs.length,
      Home: 0,
      End: tabs.length - 1
    };
    if (current < 0 || !Object.hasOwn(positions, event.key)) return;
    event.preventDefault();
    select(positions[event.key]);
    tabs[positions[event.key]].focus();
  });
  function linkedPanel() {
    return panels.findIndex(panel => '#' + panel.id === location.hash);
  }
  select(Math.max(0, linkedPanel()));
  tablist.hidden = false;
  window.addEventListener('hashchange', () => {
    const index = linkedPanel();
    if (index >= 0) {
      select(index);
      panels[index].scrollIntoView({ block: 'start' });
    }
  });
}

function setupCitation() {
  const button = $('#copy-citation');
  const code = $('#bibtex');
  const label = $('span', button);
  let reset;
  button.hidden = false;
  button.addEventListener('click', async () => {
    clearTimeout(reset);
    try {
      await navigator.clipboard.writeText(code.textContent);
      label.textContent = 'Copied';
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(code);
      selection.removeAllRanges();
      selection.addRange(range);
      const copied = document.execCommand('copy');
      label.textContent = copied ? 'Copied' : 'Text selected';
      if (copied) selection.removeAllRanges();
    }
    reset = setTimeout(() => { label.textContent = 'Copy'; }, 2200);
  });
}

setupNavigation();
setupGallery();
setupComparisons();
setupBenchmarks();
setupCitation();
