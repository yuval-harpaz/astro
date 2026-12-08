// Back and Home buttons for every page of the site (Home: the JWST news page).
// Plain ASCII (pages without a charset). Include with <script src="nav.js" defer></script> in the page head.
(() => {
  const HOME = 'jwst_latest_release.html';
  const here = location.pathname.split('/').pop();
  // data-nav="bottom" on the script tag: bottom left corner (pages with controls at the top)
  const bottom = (document.currentScript || document.querySelector('script[src$="nav.js"]')).dataset.nav === 'bottom';
  const css = document.createElement('style');
  css.textContent = `#site-nav { position: fixed; ${bottom ? 'bottom' : 'top'}: 8px; left: 8px; z-index: 99999; display: flex; gap: 6px; }
    #site-nav a { font: bold 14px/1 sans-serif; text-decoration: none; color: #fff; background: rgba(30, 38, 50, 0.85);
      border: 1px solid #8899aa; border-radius: 5px; padding: 6px 10px; }
    #site-nav a:hover { background: #3a4a60; }
    @media print { #site-nav { display: none; } }`;
  document.head.appendChild(css);
  const nav = document.createElement('nav');
  nav.id = 'site-nav';
  const back = document.createElement('a');
  back.href = HOME; back.textContent = '\u2190 Back'; back.title = 'Previous page';
  back.addEventListener('click', e => {
    let same = false;
    try { same = document.referrer && new URL(document.referrer).origin === location.origin; } catch (_) {}
    if (same && history.length > 1) { e.preventDefault(); history.back(); }  // else: Home
  });
  nav.appendChild(back);
  if (here !== HOME) {
    const home = document.createElement('a');
    home.href = HOME; home.textContent = '\u2302 Home'; home.title = 'JWST news page';
    nav.appendChild(home);
  }
  document.body.appendChild(nav);
})();
