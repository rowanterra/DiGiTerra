// The Cite dialog and the copy button of a citation, for the classic page and the guided page.
(function () {
    'use strict';

    const LABEL = 'Copy citation';

    function copied(button, ok) {
        if (!ok) {
            const text = button.parentElement.querySelector('.cite-text');
            if (text) window.getSelection().selectAllChildren(text);
        }
        button.textContent = ok ? 'Copied' : 'Citation selected: press Ctrl+C or Cmd+C';
        window.setTimeout(() => { button.textContent = LABEL; }, ok ? 2500 : 8000);
    }

    // For a page without the clipboard of the browser, such as a page served over http.
    function copyWithSelection(button) {
        const area = document.createElement('textarea');
        area.value = button.dataset.citation;
        area.setAttribute('readonly', '');
        area.style.cssText = 'position: fixed; opacity: 0;';
        // Inside the dialog, because the rest of the page takes no focus while the dialog is open.
        button.parentElement.appendChild(area);
        area.select();
        let ok = false;
        try { ok = document.execCommand('copy'); } catch (error) { ok = false; }
        area.remove();
        button.focus();
        copied(button, ok);
    }

    function copy(button) {
        if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(button.dataset.citation)
                .then(() => copied(button, true), () => copyWithSelection(button));
            return;
        }
        copyWithSelection(button);
    }

    document.addEventListener('click', (event) => {
        if (!event.target.closest) return;
        const dialog = document.getElementById('citeDialog');
        const button = event.target.closest('.cite-copy');
        if (button) copy(button);
        else if (event.target.closest('#citeButton')) {
            dialog.showModal();
            dialog.querySelector('.cite-copy').focus();
        }
        else if (event.target.closest('.cite-close') || event.target === dialog) dialog.close();
    });
})();
