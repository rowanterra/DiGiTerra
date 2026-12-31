// A setting that matters only for one choice is on the page only for that choice.
// data-show-when="splitMethod:time group" names the control, by id or by the name of its
// radio buttons, and the values with which the element is shown. A semicolon joins conditions
// that all have to be true.
(function () {
    'use strict';

    function valueOf(name) {
        const control = document.getElementById(name);
        if (control) return control.value;
        const chosen = document.querySelector(`input[name="${name}"]:checked`);
        return chosen ? chosen.value : '';
    }

    function sync() {
        document.querySelectorAll('[data-show-when]').forEach((element) => {
            const shown = element.dataset.showWhen.split(';').every((condition) => {
                const [name, values] = condition.split(':');
                return values.split(' ').includes(valueOf(name));
            });
            if (!shown) {
                // The browser refuses a form for a value that nobody can see, so a value it refuses goes back to the default.
                element.querySelectorAll('input').forEach((input) => {
                    if (!input.checkValidity()) input.value = input.defaultValue;
                });
            }
            element.classList.toggle('hidden', !shown);
        });
    }

    function start() {
        sync();
        ['change', 'click', 'reset'].forEach((kind) => document.addEventListener(kind, () => window.setTimeout(sync, 0)));
    }
    window.syncShownSettings = sync;
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
    else start();
})();
