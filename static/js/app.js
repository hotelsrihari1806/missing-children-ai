(function () {
  const csrf = (document.querySelector('meta[name=csrf]') || {}).content || '';
  document.querySelectorAll('.flash').forEach((f) => setTimeout(() => f.remove(), 7000));

  /* ---------- photo dropzones with live face check ---------- */
  document.querySelectorAll('[data-dropzone]').forEach((root) => {
    const input = root.querySelector('input[type=file]');
    const zone = root.querySelector('.dz');
    const grid = root.querySelector('.previews');
    const form = root.closest('form');
    const submit = form && form.querySelector('[data-needs-photos]');
    const max = +root.dataset.max || 1;
    let items = [];

    function sync() {
      const dt = new DataTransfer();
      items.forEach((i) => dt.items.add(i.file));
      input.files = dt.files;
      grid.innerHTML = '';
      items.forEach((it) => {
        const pv = document.createElement('div'); pv.className = 'pv';
        const img = document.createElement('img'); img.src = it.url; img.alt = 'Selected photo';
        pv.appendChild(img);
        if (it.box) {
          const b = document.createElement('div'); b.className = 'box';
          b.style.cssText = `left:${it.box[0]*100}%;top:${it.box[1]*100}%;width:${it.box[2]*100}%;height:${it.box[3]*100}%`;
          pv.appendChild(b);
        }
        const tag = document.createElement('div');
        tag.className = 'tag ' + (it.state === 'ok' ? 'ok' : it.state === 'bad' ? 'bad' : '');
        tag.textContent = it.state === 'checking' ? 'Checking the face…' : it.msg;
        pv.appendChild(tag);
        const x = document.createElement('button'); x.type = 'button'; x.className = 'x'; x.textContent = '×';
        x.setAttribute('aria-label', 'Remove photo');
        x.onclick = (e) => { e.stopPropagation(); items = items.filter((i) => i !== it); sync(); };
        pv.appendChild(x); grid.appendChild(pv);
      });
      if (submit) submit.disabled = !items.length || items.some((i) => i.state !== 'ok');
    }

    async function check(it) {
      const fd = new FormData(); fd.append('image', it.file);
      try {
        const r = await fetch('/api/check-face', { method: 'POST', body: fd, headers: { 'X-CSRF-Token': csrf } });
        const j = await r.json();
        it.box = j.box || null;
        it.state = j.ok ? 'ok' : 'bad';
        it.msg = j.ok ? `Face found${j.quality ? ' · quality ' + j.quality + '%' : ''}${j.note ? ' · ' + j.note : ''}` : j.reason;
      } catch (e) { it.state = 'bad'; it.msg = 'Could not check this photo. Try again.'; }
      sync();
    }

    function add(list) {
      [...list].forEach((f) => {
        if (items.length >= max) { if (max === 1) items = []; else return; }
        if (!/^image\//.test(f.type)) return;
        const it = { file: f, url: URL.createObjectURL(f), state: 'checking', msg: '', box: null };
        items.push(it); check(it);
      });
      sync();
    }
    zone.addEventListener('click', () => input.click());
    zone.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } });
    input.addEventListener('change', () => { const f = [...input.files]; items = max === 1 ? [] : items; add(f); });
    ['dragenter', 'dragover'].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.add('over'); }));
    ['dragleave', 'drop'].forEach((ev) => zone.addEventListener(ev, (e) => { e.preventDefault(); zone.classList.remove('over'); }));
    zone.addEventListener('drop', (e) => add(e.dataTransfer.files));
    sync();
  });

  /* ---------- multi-step form ---------- */
  document.querySelectorAll('[data-wizard]').forEach((w) => {
    const panes = [...w.querySelectorAll('.pane')];
    const tabs = [...w.querySelectorAll('.wiz-steps li')];
    let at = 0;
    function show(n) {
      at = n;
      panes.forEach((p, i) => p.classList.toggle('on', i === n));
      tabs.forEach((t, i) => { t.classList.toggle('on', i === n); t.classList.toggle('done', i < n); });
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
    w.querySelectorAll('[data-next]').forEach((b) => b.addEventListener('click', () => {
      const bad = [...panes[at].querySelectorAll('input,select,textarea')].find((el) => !el.checkValidity());
      if (bad) { bad.reportValidity(); return; }
      show(Math.min(at + 1, panes.length - 1));
    }));
    w.querySelectorAll('[data-prev]').forEach((b) => b.addEventListener('click', () => show(Math.max(at - 1, 0))));
    show(0);
  });

  /* ---------- match feedback ---------- */
  document.querySelectorAll('[data-fb]').forEach((btn) => btn.addEventListener('click', async () => {
    const wrap = btn.closest('.fb');
    const was = btn.classList.contains('on');
    const value = was ? 'clear' : btn.dataset.fb;
    const r = await fetch(`/matches/${wrap.dataset.id}/feedback`, {
      method: 'POST', headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': csrf }, body: JSON.stringify({ value }) });
    if (!r.ok) return;
    wrap.querySelectorAll('[data-fb]').forEach((b) => b.classList.remove('on'));
    if (!was) btn.classList.add('on');
    wrap.querySelector('.fb-status').textContent = was ? '' : 'Saved. This improves the accuracy figures.';
  }));
})();
