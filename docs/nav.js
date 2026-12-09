// Back and Home buttons for every page of the site (Home: the JWST news page, or the script tag's data-home).
// Plain ASCII (pages without a charset). Include with <script src="nav.js" defer></script> in the page head.
(() => {
  const me = document.currentScript || document.querySelector('script[src$="nav.js"]');
  const HOME = me.dataset.home || 'jwst_latest_release.html';
  const here = location.pathname.split('/').pop();
  // data-nav="bottom" on the script tag: bottom left corner (pages with controls at the top)
  const bottom = me.dataset.nav === 'bottom';
  const css = document.createElement('style');
  css.textContent = `#site-nav { position: fixed; ${bottom ? 'bottom' : 'top'}: 8px; left: 8px; z-index: 99999; display: flex; gap: 6px; }
    #site-nav a { font: bold 14px/1 sans-serif; text-decoration: none; color: #fff; background: rgba(30, 38, 50, 0.85);
      border: 1px solid #8899aa; border-radius: 5px; padding: 6px 10px; }
    #site-nav a:hover { background: #3a4a60; }
    @media print { #site-nav { display: none; } }`;
  document.head.appendChild(css);
  const nav = document.createElement('nav');
  nav.id = 'site-nav';
  // Back: the page (or view) you came from, on this site or another; none in a fresh tab, except on pages that change
  // views in place (data-home): there it may appear before any view, and goes Home when there is nothing to go back to
  if (history.length > 1 || me.dataset.home) {
    const back = document.createElement('a');
    back.href = '#'; back.textContent = '\u2190 Back'; back.title = 'Previous page';
    back.addEventListener('click', e => { e.preventDefault(); if (history.length > 1) history.back(); else location.href = HOME; });
    nav.appendChild(back);
  }
  if (here !== HOME || me.dataset.home) {
    const home = document.createElement('a');
    home.href = HOME; home.textContent = '\u2302 Home'; home.title = HOME === 'jwst_latest_release.html' ? 'JWST news page' : 'Start page';
    nav.appendChild(home);
  }
  if (nav.children.length) document.body.appendChild(nav);
})();
