/* Example gallery: three recorded cases and one image/map wipe slider. Scores come from data/comparisons.json. */
'use strict';
(() => {
  const gallery = document.getElementById('gallery');
  if (!gallery) return;

  const CASES = [
    {
      dir: 'kadid10k_test-i09', a: 'JPEG compression', b: 'colour shift',
      caption: 'KADID-10k, held out. PSNR 25.18 and 25.16 dB; MOS 3.67 for A, 1.47 for B. JLD prefers A. DISTS and LPIPS-VGG prefer B.',
    },
    {
      dir: 'tid2013-i19', a: 'chromatic aberration', b: 'local block distortions',
      caption: 'TID2013, nearly equal PSNR. JLD prefers A and its map finds the blocks in B. DISTS and LPIPS-VGG prefer B.',
    },
    {
      dir: 'tid2013-i04', a: 'high-frequency noise', b: 'patterned noise',
      caption: 'TID2013, nearly equal PSNR. JLD prefers A. DISTS and LPIPS-VGG prefer B.',
    },
  ];

  const $ = id => document.getElementById(id);
  const tabs = [...gallery.querySelectorAll('[role="tab"]')];

  function show(index) {
    const item = CASES[index];
    const base = `assets/comparisons/${item.dir}/`;
    $('g-ref').src = base + 'reference.png';
    $('g-a').src = base + 'A.png';
    $('g-b').src = base + 'B.png';
    $('g-a-map').src = base + 'A-map.png';
    $('g-b-map').src = base + 'B-map.png';
    $('g-a-label').textContent = item.a;
    $('g-b-label').textContent = item.b;
    $('g-caption').textContent = item.caption;
    tabs.forEach((tab, i) => {
      tab.setAttribute('aria-selected', String(i === index));
      tab.tabIndex = i === index ? 0 : -1;
    });
  }

  tabs.forEach((tab, i) => {
    tab.addEventListener('click', () => show(i));
    tab.addEventListener('keydown', event => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (!step) return;
      event.preventDefault();
      const next = (i + step + tabs.length) % tabs.length;
      show(next);
      tabs[next].focus();
    });
  });

  const cut = $('g-cut');
  const setCut = () => gallery.querySelectorAll('.wipe').forEach(w => w.style.setProperty('--cut', `${100 - cut.value}%`));
  cut.addEventListener('input', setCut);
  setCut();
  tabs.forEach((tab, i) => { tab.tabIndex = i === 0 ? 0 : -1; });
})();
