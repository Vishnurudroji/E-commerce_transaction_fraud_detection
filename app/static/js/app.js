/* FraudShield — shared frontend controller
   Handles the theme editions, navigation, dropdowns, tabs, file inputs,
   toasts, JSON helpers, Chart.js lifecycle and the dataset preview table. */
(function () {
  'use strict';

  var FS = (window.FS = window.FS || {});
  var THEME_KEY = 'fraudshield-theme';

  function qs(selector, root) {
    return (root || document).querySelector(selector);
  }

  function qsa(selector, root) {
    return Array.prototype.slice.call((root || document).querySelectorAll(selector));
  }

  function csrfToken() {
    var meta = qs('meta[name="csrf-token"]');
    return meta ? meta.getAttribute('content') : '';
  }

  function escapeHtml(value) {
    var div = document.createElement('div');
    div.textContent = value === null || value === undefined ? '' : String(value);
    return div.innerHTML;
  }

  function fmtPct(value, digits) {
    if (value === null || value === undefined || value === '') return '—';
    var n = Number(value);
    if (!isFinite(n)) return '—';
    return (n * 100).toFixed(digits === undefined ? 1 : digits) + '%';
  }

  function fmtNum(value) {
    if (value === null || value === undefined || value === '') return '—';
    var n = Number(value);
    return isFinite(n) ? n.toLocaleString() : String(value);
  }

  function request(url, options) {
    options = options || {};
    var headers = Object.assign({ Accept: 'application/json' }, options.headers || {});
    var config = {
      method: options.method || 'GET',
      credentials: 'same-origin',
      headers: headers
    };
    if (options.body !== undefined) {
      if (options.body instanceof FormData) {
        config.body = options.body;
      } else if (typeof options.body === 'string') {
        config.body = options.body;
        if (!headers['Content-Type']) headers['Content-Type'] = 'application/json';
      } else {
        config.body = JSON.stringify(options.body);
        headers['Content-Type'] = 'application/json';
      }
    }
    if (config.method !== 'GET' && config.method !== 'HEAD') {
      headers['X-CSRFToken'] = csrfToken();
    }
    return fetch(url, config).then(function (response) {
      return response.text().then(function (text) {
        var payload = null;
        try { payload = text ? JSON.parse(text) : null; } catch (e) { payload = null; }
        if (!response.ok || (payload && payload.ok === false)) {
          var message = (payload && payload.error) || ('Request failed (' + response.status + ').');
          var error = new Error(message);
          error.status = response.status;
          error.payload = payload;
          throw error;
        }
        if (!payload) throw new Error('The server returned an unexpected response.');
        return payload;
      });
    });
  }

  FS.qs = qs;
  FS.qsa = qsa;
  FS.escapeHtml = escapeHtml;
  FS.fmtPct = fmtPct;
  FS.fmtNum = fmtNum;
  FS.request = request;
  FS.getJSON = function (url) { return request(url); };
  FS.postJSON = function (url, body) { return request(url, { method: 'POST', body: body }); };
  FS.postForm = function (url, formData) {
    return request(url, { method: 'POST', body: formData });
  };

  /* ---------------------------------------------------------------------
     Toasts
     --------------------------------------------------------------------- */
  function toast(message, type, timeout) {
    var stack = qs('[data-toast-stack]');
    if (!stack) return;
    var el = document.createElement('div');
    el.className = 'toast ' + (type || '');
    el.setAttribute('role', 'status');
    el.innerHTML = '<div>' + escapeHtml(message) + '</div>';
    stack.appendChild(el);
    window.setTimeout(function () {
      el.style.opacity = '0';
      el.style.transform = 'translateY(6px)';
      el.style.transition = 'opacity .18s ease, transform .18s ease';
      window.setTimeout(function () { el.remove(); }, 220);
    }, timeout || 4200);
  }
  FS.toast = toast;

  /* ---------------------------------------------------------------------
     Theme editions
     --------------------------------------------------------------------- */
  function syncThemeChoices() {
    var current = document.documentElement.getAttribute('data-theme') || 'ocean';
    qsa('[data-theme-choice]').forEach(function (button) {
      var active = button.getAttribute('data-theme-choice') === current;
      button.classList.toggle('active', active);
      button.setAttribute('aria-checked', active ? 'true' : 'false');
      var check = button.querySelector('.theme-check');
      if (check) check.style.display = active ? 'block' : 'none';
    });
  }

  function applyTheme(theme, persist) {
    if (!theme) return;
    document.documentElement.setAttribute('data-theme', theme);
    if (persist) {
      try { localStorage.setItem(THEME_KEY, theme); } catch (e) {}
    }
    syncThemeChoices();
    document.dispatchEvent(new CustomEvent('fraudshield:theme', { detail: { theme: theme } }));
  }
  FS.applyTheme = applyTheme;

  /* ---------------------------------------------------------------------
     Dropdowns, sidebar, public navigation
     --------------------------------------------------------------------- */
  function closeDropdowns(except) {
    qsa('[data-dropdown]').forEach(function (dropdown) {
      if (dropdown === except) return;
      var menu = dropdown.querySelector('.dropdown-menu');
      var toggle = dropdown.querySelector('[data-dropdown-toggle]');
      if (menu) menu.classList.remove('open');
      if (toggle) toggle.setAttribute('aria-expanded', 'false');
    });
  }

  function initDropdowns() {
    qsa('[data-dropdown-toggle]').forEach(function (toggle) {
      toggle.addEventListener('click', function (event) {
        event.preventDefault();
        event.stopPropagation();
        var dropdown = toggle.closest('[data-dropdown]');
        var menu = dropdown ? dropdown.querySelector('.dropdown-menu') : null;
        var open = menu && menu.classList.contains('open');
        closeDropdowns(dropdown);
        if (menu) menu.classList.toggle('open', !open);
        toggle.setAttribute('aria-expanded', open ? 'false' : 'true');
      });
    });
    document.addEventListener('click', function (event) {
      if (!event.target.closest('[data-dropdown]')) closeDropdowns(null);
    });
    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape') {
        closeDropdowns(null);
        closeSidebar();
        var publicLinks = qs('[data-public-links]');
        if (publicLinks) publicLinks.classList.remove('open');
      }
    });
  }

  function closeSidebar() {
    var sidebar = qs('[data-sidebar]');
    var scrim = qs('[data-sidebar-scrim]');
    if (sidebar) sidebar.classList.remove('open');
    if (scrim) scrim.classList.remove('show');
  }

  function initNavigation() {
    var sidebarToggle = qs('[data-sidebar-toggle]');
    var sidebar = qs('[data-sidebar]');
    var scrim = qs('[data-sidebar-scrim]');
    if (sidebarToggle && sidebar) {
      sidebarToggle.addEventListener('click', function () {
        var open = sidebar.classList.toggle('open');
        if (scrim) scrim.classList.toggle('show', open);
      });
    }
    if (scrim) scrim.addEventListener('click', closeSidebar);

    var publicToggle = qs('[data-public-nav-toggle]');
    var publicLinks = qs('[data-public-links]');
    if (publicToggle && publicLinks) {
      publicToggle.addEventListener('click', function () {
        publicLinks.classList.toggle('open');
      });
    }
  }

  /* The in-app browser back/forward cache can restore an open sidebar. */
  window.addEventListener('pageshow', function () {
    closeSidebar();
    closeDropdowns(null);
  });

  /* ---------------------------------------------------------------------
     Tabs
     --------------------------------------------------------------------- */
  function initTabs() {
    qsa('[data-tabs]').forEach(function (root) {
      var buttons = qsa('[data-tab]', root);
      buttons.forEach(function (button) {
        button.addEventListener('click', function () {
          var target = button.getAttribute('data-tab');
          buttons.forEach(function (other) {
            other.classList.toggle('active', other === button);
            other.setAttribute('aria-selected', other === button ? 'true' : 'false');
          });
          qsa('[data-tab-panel]', root.parentNode || document).forEach(function (panel) {
            panel.classList.toggle('active', panel.getAttribute('data-tab-panel') === target);
          });
        });
      });
    });
  }

  /* ---------------------------------------------------------------------
     Password reveal + strength meter
     --------------------------------------------------------------------- */
  function initPasswordTools() {
    qsa('[data-toggle-password]').forEach(function (button) {
      button.addEventListener('click', function () {
        var input = qs(button.getAttribute('data-toggle-password'));
        if (!input) return;
        var reveal = input.type === 'password';
        input.type = reveal ? 'text' : 'password';
        button.setAttribute('aria-label', reveal ? 'Hide password' : 'Show password');
      });
    });

    var meter = qs('[data-password-meter]');
    var strength = qs('[data-password-strength]');
    if (meter && strength) {
      var bars = qsa('span', strength);
      meter.addEventListener('input', function () {
        var value = meter.value || '';
        var score = 0;
        if (value.length >= 8) score += 1;
        if (/[A-Z]/.test(value) && /[a-z]/.test(value)) score += 1;
        if (/[0-9]/.test(value)) score += 1;
        if (/[^A-Za-z0-9]/.test(value) && value.length >= 10) score += 1;
        bars.forEach(function (bar, index) {
          bar.className = '';
          if (index < score) bar.className = score >= 3 ? 'on' : 'warn';
        });
      });
    }
  }

  /* ---------------------------------------------------------------------
     Demo account fill buttons (only rendered when explicitly enabled)
     --------------------------------------------------------------------- */
  function initDemoFill() {
    qsa('[data-demo-email]').forEach(function (button) {
      button.addEventListener('click', function () {
        var email = qs('#email');
        var password = qs('#password');
        if (email) email.value = button.getAttribute('data-demo-email') || '';
        if (password) password.value = button.getAttribute('data-demo-password') || '';
        var first = email || password;
        if (first) first.focus();
        toast('Demo credentials filled. Review them, then sign in.', 'success');
      });
    });
  }

  /* ---------------------------------------------------------------------
     File pickers and dropzones
     --------------------------------------------------------------------- */
  function humanSize(bytes) {
    if (!bytes) return '0 B';
    var units = ['B', 'KB', 'MB', 'GB'];
    var index = 0;
    var size = bytes;
    while (size >= 1024 && index < units.length - 1) { size /= 1024; index += 1; }
    return (index === 0 ? size.toFixed(0) : size.toFixed(1)) + ' ' + units[index];
  }

  function initFileInputs() {
    qsa('[data-file-input]').forEach(function (input) {
      var scope = input.closest('form') || document;
      var chip = qs('[data-file-chip]', scope);
      var name = qs('[data-file-name]', scope);
      var size = qs('[data-file-size]', scope);
      var clear = qs('[data-file-clear]', scope);
      var dropzone = qs('[data-dropzone]', scope);

      function render() {
        var file = input.files && input.files[0];
        if (chip) chip.classList.toggle('show', !!file);
        if (name) name.textContent = file ? file.name : 'No file selected';
        if (size) size.textContent = file ? humanSize(file.size) : '';
      }
      input.addEventListener('change', render);

      if (clear) {
        clear.addEventListener('click', function () {
          input.value = '';
          render();
        });
      }
      if (dropzone) {
        ['dragenter', 'dragover'].forEach(function (eventName) {
          dropzone.addEventListener(eventName, function (event) {
            event.preventDefault();
            dropzone.classList.add('dragover');
          });
        });
        ['dragleave', 'drop'].forEach(function (eventName) {
          dropzone.addEventListener(eventName, function (event) {
            event.preventDefault();
            dropzone.classList.remove('dragover');
          });
        });
        dropzone.addEventListener('drop', function (event) {
          if (!event.dataTransfer || !event.dataTransfer.files.length) return;
          try {
            input.files = event.dataTransfer.files;
            render();
          } catch (e) {
            toast('Your browser did not accept the dropped file. Use the file browser instead.', 'warning');
          }
        });
      }
      render();
    });

    qsa('form[data-upload-form]').forEach(function (form) {
      form.addEventListener('submit', function () {
        var progress = qs('[data-upload-progress]', form);
        if (progress) progress.classList.add('show');
        var button = form.querySelector('button[type="submit"]');
        if (button) { button.disabled = true; button.textContent = 'Uploading…'; }
      });
    });
  }

  /* ---------------------------------------------------------------------
     Chart.js lifecycle
     --------------------------------------------------------------------- */
  function chart(canvasId, config) {
    var canvas = typeof canvasId === 'string' ? document.getElementById(canvasId) : canvasId;
    if (!canvas || !window.Chart) return null;
    var style = getComputedStyle(document.documentElement);
    if (window.Chart.defaults) {
      window.Chart.defaults.font.family = style.getPropertyValue('--font-body').trim() || 'Inter, sans-serif';
      window.Chart.defaults.font.size = 11;
      window.Chart.defaults.color = style.getPropertyValue('--muted').trim() || '#5D7280';
    }
    var existing = window.Chart.getChart(canvas);
    if (existing) existing.destroy();
    return new window.Chart(canvas.getContext('2d'), config);
  }
  FS.chart = chart;

  function chartColors() {
    var css = getComputedStyle(document.documentElement);
    function read(name, fallback) { return css.getPropertyValue(name).trim() || fallback; }
    return {
      c1: read('--chart-1', '#0F2A43'),
      c2: read('--chart-2', '#1D5B7E'),
      c3: read('--chart-3', '#6FA3BF'),
      c4: read('--chart-4', '#C9E4F2'),
      c5: read('--chart-5', '#A3283C'),
      success: read('--success', '#1F6F4A'),
      danger: read('--danger', '#A3283C'),
      warning: read('--warning', '#9A5E16'),
      grid: read('--grid-line', 'rgba(15,42,67,0.09)'),
      surface: read('--surface', '#FFFFFF'),
      muted: read('--muted', '#5D7280')
    };
  }
  FS.chartColors = chartColors;

  /* ---------------------------------------------------------------------
     Dataset preview
     --------------------------------------------------------------------- */
  function datasetPreview(root) {
    var url = root.getAttribute('data-preview-url');
    if (!url) return;
    var table = qs('[data-preview-table]', root);
    var head = qs('[data-preview-head]', root);
    var body = qs('[data-preview-body]', root);
    var meta = qs('[data-preview-meta]', root);
    var pages = qs('[data-preview-pages]', root);
    var search = qs('[data-preview-search]', root);
    var sort = qs('[data-preview-sort]', root);
    var direction = qs('[data-preview-direction]', root);
    var size = qs('[data-preview-size]', root);
    var refresh = qs('[data-preview-refresh]', root);
    var state = { page: 1, per_page: 20, search: '', sort: '', direction: 'asc' };
    var timer = null;

    function loading() {
      if (body) {
        body.innerHTML = '<tr><td colspan="20"><div class="empty-state" style="padding:2rem">' +
          '<div class="icon-box"><svg class="i"><use href="#icon-loader"></use></svg></div>' +
          '<p>Loading rows…</p></div></td></tr>';
      }
    }

    function render(data) {
      var columns = data.columns || [];
      if (head) {
        head.innerHTML = '<tr>' + columns.map(function (column) {
          return '<th>' + escapeHtml(column) + '</th>';
        }).join('') + '</tr>';
      }
      var rows = data.rows || [];
      if (!rows.length) {
        if (body) {
          body.innerHTML = '<tr><td colspan="' + Math.max(1, columns.length) + '">' +
            '<div class="empty-state" style="padding:2rem"><h4>No matching rows</h4>' +
            '<p>Try a different search or refresh the preview.</p></div></td></tr>';
        }
      } else if (body) {
        body.innerHTML = rows.map(function (row) {
          return '<tr>' + columns.map(function (column) {
            var value = row[column];
            if (value === null || value === undefined) value = '';
            return '<td class="small">' + escapeHtml(value) + '</td>';
          }).join('') + '</tr>';
        }).join('');
      }
      if (meta) {
        var start = data.total ? (data.page - 1) * data.per_page + 1 : 0;
        var end = Math.min(data.page * data.per_page, data.total);
        meta.textContent = 'Showing ' + fmtNum(start) + '–' + fmtNum(end) + ' of ' + fmtNum(data.total) + ' rows';
      }
      if (pages) {
        pages.innerHTML = '';
        var totalPages = data.pages || 1;
        var candidates = [];
        for (var p = Math.max(1, data.page - 2); p <= Math.min(totalPages, data.page + 2); p += 1) candidates.push(p);
        function add(label, page, disabled, active) {
          var button = document.createElement('button');
          button.type = 'button';
          button.className = 'page-link' + (active ? ' active' : '') + (disabled ? ' disabled' : '');
          button.textContent = label;
          if (!disabled && !active) button.addEventListener('click', function () { state.page = page; load(); });
          pages.appendChild(button);
        }
        add('Previous', data.page - 1, data.page <= 1, false);
        candidates.forEach(function (page) { add(String(page), page, false, page === data.page); });
        add('Next', data.page + 1, data.page >= totalPages, false);
      }
    }

    function load() {
      loading();
      var params = new URLSearchParams({
        page: String(state.page),
        per_page: String(state.per_page),
        direction: state.direction
      });
      if (state.search) params.set('search', state.search);
      if (state.sort) params.set('sort', state.sort);
      request(url + '?' + params.toString()).then(function (payload) {
        render(payload.data || {});
      }).catch(function (error) {
        if (body) {
          body.innerHTML = '<tr><td colspan="20"><div class="empty-state" style="padding:2rem">' +
            '<h4>Preview unavailable</h4><p>' + escapeHtml(error.message) + '</p></div></td></tr>';
        }
        if (meta) meta.textContent = 'Could not load the preview.';
      });
    }

    if (search) {
      search.addEventListener('input', function () {
        window.clearTimeout(timer);
        timer = window.setTimeout(function () { state.search = search.value.trim(); state.page = 1; load(); }, 320);
      });
    }
    if (sort) sort.addEventListener('change', function () { state.sort = sort.value; state.page = 1; load(); });
    if (direction) direction.addEventListener('change', function () { state.direction = direction.value; load(); });
    if (size) size.addEventListener('change', function () { state.per_page = parseInt(size.value, 10) || 20; state.page = 1; load(); });
    if (refresh) refresh.addEventListener('click', load);
    load();
  }
  FS.datasetPreview = datasetPreview;

  /* ---------------------------------------------------------------------
     Polling helper
     --------------------------------------------------------------------- */
  function poll(options) {
    var stopped = false;
    var timer = null;
    function tick() {
      request(options.url).then(function (payload) {
        if (stopped) return;
        var data = payload.data || payload;
        if (options.onData) options.onData(data, payload);
        var finished = options.done ? options.done(data, payload) : false;
        if (finished) { stopped = true; return; }
        timer = window.setTimeout(tick, options.interval || 2200);
      }).catch(function (error) {
        if (stopped) return;
        if (options.onError) options.onError(error);
        timer = window.setTimeout(tick, Math.max(4000, options.interval || 2200));
      });
    }
    tick();
    return {
      stop: function () { stopped = true; window.clearTimeout(timer); }
    };
  }
  FS.poll = poll;

  /* ---------------------------------------------------------------------
     Contribution bars (used by live prediction responses)
     --------------------------------------------------------------------- */
  function renderContributions(container, contributions) {
    if (!container) return;
    if (!contributions || !contributions.length) {
      container.innerHTML = '<p class="small muted">No per-feature contributions were returned for this prediction.</p>';
      return;
    }
    var max = 0;
    contributions.forEach(function (item) { max = Math.max(max, Math.abs(Number(item.contribution) || 0)); });
    container.innerHTML = contributions.map(function (item) {
      var value = Number(item.contribution) || 0;
      var width = max ? Math.max(2, Math.min(100, Math.abs(value) / max * 100)) : 0;
      var positive = value >= 0;
      return '<div class="contrib-bar">' +
        '<span class="mono tiny" title="' + escapeHtml(item.feature) + '">' + escapeHtml(item.feature) + '</span>' +
        '<span class="contrib-track"><span class="contrib-fill ' + (positive ? 'positive' : 'negative') + '" style="width:' + width + '%"></span></span>' +
        '<span class="text-right ' + (positive ? '' : 'muted') + '">' + (positive ? '+' : '') + value.toFixed(3) + '</span>' +
        '</div>';
    }).join('');
  }
  FS.renderContributions = renderContributions;

  /* ---------------------------------------------------------------------
     Boot
     --------------------------------------------------------------------- */
  document.addEventListener('DOMContentLoaded', function () {
    syncThemeChoices();
    initDropdowns();
    initNavigation();
    initTabs();
    initPasswordTools();
    initDemoFill();
    initFileInputs();

    qsa('[data-theme-choice]').forEach(function (button) {
      button.addEventListener('click', function () {
        applyTheme(button.getAttribute('data-theme-choice'), true);
        var menu = button.closest('.dropdown-menu');
        if (menu) menu.classList.remove('open');
        var toggle = menu ? menu.parentNode.querySelector('[data-dropdown-toggle]') : null;
        if (toggle) toggle.setAttribute('aria-expanded', 'false');
      });
    });

    document.addEventListener('fraudshield:theme', function () {
      /* Page scripts can listen if they need to redraw charts. */
    });
  });
})();