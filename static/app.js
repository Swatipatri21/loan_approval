// ── Dark mode ────────────────────────────────────────────────
function toggleDark() {
  document.body.classList.toggle('dark');
  const btn = document.querySelector('.dark-toggle');
  btn.textContent = document.body.classList.contains('dark') ? '☀️' : '🌙';
  localStorage.setItem('darkMode', document.body.classList.contains('dark'));
}

// Restore dark mode preference on load
(function() {
  if (localStorage.getItem('darkMode') === 'true') {
    document.body.classList.add('dark');
    const btn = document.querySelector('.dark-toggle');
    if (btn) btn.textContent = '☀️';
  }
})();

// ── Multi-step form ──────────────────────────────────────────
let currentStep = 1;

function nextStep(target) {
  // Validate required fields in current step before advancing
  if (target > currentStep) {
    const currentEl = document.getElementById(`step-${currentStep}`);
    const required  = currentEl.querySelectorAll('[required]');
    let valid = true;
    required.forEach(el => {
      el.style.borderColor = '';
      if (!el.value) { el.style.borderColor = '#ef4444'; valid = false; }
    });
    if (!valid) return;
  }

  document.getElementById(`step-${currentStep}`).classList.remove('active');
  document.getElementById(`step-dot-${currentStep}`).classList.remove('active');

  // Mark passed steps as done
  if (target > currentStep) {
    document.getElementById(`step-dot-${currentStep}`).classList.add('done');
    document.querySelectorAll('.step-line')[currentStep - 1]?.classList.add('done');
  } else {
    document.getElementById(`step-dot-${currentStep}`).classList.remove('done');
    document.querySelectorAll('.step-line')[currentStep - 1]?.classList.remove('done');
  }

  currentStep = target;
  document.getElementById(`step-${currentStep}`).classList.add('active');
  document.getElementById(`step-dot-${currentStep}`).classList.add('active');

  window.scrollTo({ top: 0, behavior: 'smooth' });
}
