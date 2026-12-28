// The Model Card in the desktop application, for the classic page and the guided page.
//
// In a browser the link opens a tab of its own. The desktop window gives such a link to the
// default browser, which has no session of the application, so the card was not found there.
// The desktop application shows the card in a dialog of its window.
(function () {
    'use strict';

    const CARD = /\/user-visualizations\/model_card\.html$/;
    let dialog = null;

    function part(tag, style, text) {
        const element = document.createElement(tag);
        element.style.cssText = style;
        if (text) element.textContent = text;
        return element;
    }

    function build() {
        dialog = part('dialog', 'width: min(960px, 94vw); height: 90vh; max-width: none; max-height: none; padding: 0; border: 1px solid #8a8a80; border-radius: 6px; background: #ffffff; overflow: hidden;');
        dialog.id = 'modelCardDialog';
        dialog.setAttribute('aria-label', 'Model card');
        const bar = part('div', 'display: flex; align-items: center; gap: 8px; height: 48px; box-sizing: border-box; padding: 8px 12px; border-bottom: 1px solid #cfcfc6;');
        const note = part('p', 'flex: 1; margin: 0; font-size: 0.9rem; color: #1c1c1a; overflow-wrap: anywhere;');
        note.setAttribute('role', 'status');
        const save = part('button', 'padding: 4px 12px;', 'Save');
        const close = part('button', 'padding: 4px 12px;', 'Close');
        save.type = close.type = 'button';
        const frame = part('iframe', 'display: block; width: 100%; height: calc(100% - 48px); border: 0;');
        frame.title = 'Model card';
        bar.append(note, save, close);
        dialog.append(bar, frame);
        document.body.appendChild(dialog);
        close.addEventListener('click', () => dialog.close());
        dialog.addEventListener('click', (event) => { if (event.target === dialog) dialog.close(); });
        dialog.addEventListener('close', () => { frame.src = 'about:blank'; });
        save.addEventListener('click', async () => {
            note.textContent = '';
            const answer = await window.pywebview.api.save_file('model_card.html', 'model_card.html', { run: dialog.dataset.run })
                .catch(() => ({ message: 'DiGiTerra could not save the file. Select another folder and save again.' }));
            if (answer && answer.message) note.textContent = answer.message;
            else if (answer && answer.saved) note.textContent = `Saved ${answer.path || 'model_card.html'}`;
        });
        dialog.parts = { note, save, frame };
    }

    async function show(url) {
        if (!dialog) build();
        const { note, save, frame } = dialog.parts;
        dialog.dataset.run = url.searchParams.get('run') || '';
        note.textContent = '';
        save.disabled = true;
        if (!dialog.open) dialog.showModal();
        // The server refuses the card of a model that another tab replaced, and says so.
        const response = await fetch(url.href, { credentials: 'same-origin' }).catch(() => null);
        if (!response || !response.ok) {
            const body = response ? await response.json().catch(() => ({})) : {};
            note.textContent = body.error || 'DiGiTerra could not open the model card.';
            return;
        }
        frame.src = url.href;
        save.disabled = false;
    }

    document.addEventListener('click', (event) => {
        if (!window.pywebview || !window.pywebview.api || !event.target.closest) return;
        const link = event.target.closest('a[href]');
        if (!link) return;
        const url = new URL(link.href, window.location.origin);
        if (url.origin !== window.location.origin || !CARD.test(url.pathname)) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        show(url);
    }, true);
})();
